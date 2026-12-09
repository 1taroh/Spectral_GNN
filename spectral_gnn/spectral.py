import math

import torch
from torch import nn


_DTYPES = {
    torch.float32: (torch.float32, torch.complex64),
    torch.float64: (torch.float64, torch.complex128),
    torch.complex64: (torch.float32, torch.complex64),
    torch.complex128: (torch.float64, torch.complex128),
}


def graph_laplacian(
    adjacency: torch.Tensor,
    kind: str = "symmetric_normalized",
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a Laplacian; isolated nodes have zero rows and columns.

    Adjacency must be real, finite, symmetric, and nonnegative. Self loops
    are allowed and contribute to the degree. No self loops are added.
    """
    if dtype not in _DTYPES:
        raise ValueError("dtype must be float32, float64, complex64, or complex128")
    if kind not in {"combinatorial", "symmetric_normalized", "random_walk"}:
        raise ValueError(f"Unknown Laplacian kind: {kind}")
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1] or not adjacency.shape[0]:
        raise ValueError("adjacency must be a nonempty square matrix")
    if adjacency.is_complex():
        raise ValueError("adjacency must be real")
    a = adjacency.detach().to(dtype=_DTYPES[dtype][0])
    if not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("adjacency must be finite and nonnegative")
    if not torch.allclose(a, a.T):
        raise ValueError("adjacency must be symmetric")
    # Remove tiny asymmetry admitted by allclose.
    a = (a + a.T) / 2
    degree = a.sum(dim=1)
    if kind == "combinatorial":
        laplacian = torch.diag(degree) - a
    else:
        active = degree > 0
        safe_degree = torch.where(active, degree, torch.ones_like(degree))
        identity = torch.diag(active.to(a.dtype))
        if kind == "symmetric_normalized":
            scale = safe_degree.rsqrt() * active
            laplacian = identity - scale[:, None] * a * scale[None, :]
        else:
            laplacian = identity - a / safe_degree[:, None]
    return laplacian.to(dtype=dtype)


class SpectralBasis(nn.Module):
    """Cached eig basis and explicit inverse for a fixed graph.

    Real dtype selections use the corresponding complex dtype for spectral
    operations. Modes are sorted by ascending real eigenvalue. Eigenvectors
    in repeated eigenspaces are solver-dependent; retain the same basis when
    reusing learned per-mode filters.
    """

    def __init__(self, adjacency: torch.Tensor, kind: str = "symmetric_normalized",
                 *, dtype: torch.dtype = torch.float32):
        super().__init__()
        laplacian = graph_laplacian(adjacency, kind, dtype=dtype)
        with torch.no_grad():
            values, vectors = torch.linalg.eig(laplacian)
            order = values.real.argsort(stable=True)
            values, vectors = values[order], vectors[:, order]
            inverse = torch.linalg.inv(vectors)
        self.kind = kind
        self.register_buffer("eigenvalues", values)
        self.register_buffer("vectors", vectors)
        self.register_buffer("inverse", inverse)

    @property
    def num_nodes(self) -> int:
        return self.vectors.shape[0]

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.inverse @ x.to(device=self.vectors.device, dtype=self.vectors.dtype)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.vectors @ x.to(device=self.vectors.device, dtype=self.vectors.dtype)


class SpectralConv(nn.Module):
    """Per-mode channel mixing on (..., nodes, in_channels) tensors.

    Each mode has a complex (in_channels, out_channels) weight matrix.
    Output is complex. Bias is a node-shared bias in the vertex domain.
    Activation is supplied separately by the caller.
    """

    def __init__(self, in_channels: int, out_channels: int, basis: SpectralBasis,
                 *, bias: bool = True):
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("channel counts must be positive")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.basis = basis
        factory = {"dtype": basis.vectors.dtype, "device": basis.vectors.device}
        self.weight = nn.Parameter(torch.empty(basis.num_nodes, in_channels, out_channels, **factory))
        self.bias = nn.Parameter(torch.zeros(out_channels, **factory)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(3 / (self.in_channels + self.out_channels))
        with torch.no_grad():
            self.weight.real.uniform_(-bound, bound)
            self.weight.imag.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-2:] != (self.basis.num_nodes, self.in_channels):
            raise ValueError(f"expected (..., {self.basis.num_nodes}, {self.in_channels}) input")
        spectrum = self.basis.transform(x)
        output = self.basis.reconstruct(torch.einsum("...ni,nio->...no", spectrum, self.weight))
        return output if self.bias is None else output + self.bias
