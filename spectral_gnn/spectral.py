import networkx as nx
import torch
from torch import nn


def graph_laplacian(
    graph: nx.Graph,
    kind: str = "symmetric_normalized",
) -> torch.Tensor:
    """Dense Laplacian in graph node order, using edge 'weight' attributes."""
    if not nx.is_connected(graph):
        raise ValueError("graph must be connected")
    if kind == "combinatorial":
        laplacian = nx.laplacian_matrix(graph)
    elif kind == "symmetric_normalized":
        laplacian = nx.normalized_laplacian_matrix(graph)
    else:
        raise ValueError(f"Unknown Laplacian kind: {kind}")
    return torch.from_numpy(laplacian.toarray())


class SpectralBasis(nn.Module):
    """Cached eig basis and explicit inverse for a fixed graph.

    Real dtype selections use the corresponding complex dtype for spectral
    operations. Modes are sorted by ascending real eigenvalue. Eigenvectors
    in repeated eigenspaces are solver-dependent; retain the same basis when
    reusing learned per-mode filters.
    """

    def __init__(self, graph: nx.Graph, kind: str = "symmetric_normalized",
                 *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.nodes = list(graph.nodes)
        laplacian = graph_laplacian(graph, kind)
        with torch.no_grad():
            values, vectors = torch.linalg.eig(laplacian.to(dtype))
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
    """One complex weight per mode on (..., nodes, 1) tensors.

    Bias is a node-shared scalar in the vertex domain.
    Activation is supplied separately by the caller.
    """

    def __init__(self, basis: SpectralBasis, *, bias: bool = True):
        super().__init__()
        self.basis = basis
        factory = {"dtype": basis.vectors.dtype, "device": basis.vectors.device}
        self.weight = nn.Parameter(torch.empty(basis.num_nodes, 1, **factory))
        self.bias = nn.Parameter(torch.zeros(1, **factory)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.weight.real.uniform_(-1, 1)
            self.weight.imag.uniform_(-1, 1)
            if self.bias is not None:
                self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-2:] != (self.basis.num_nodes, 1):
            raise ValueError(f"expected (..., {self.basis.num_nodes}, 1) input")
        spectrum = self.basis.transform(x)
        output = self.basis.reconstruct(spectrum * self.weight)
        return output if self.bias is None else output + self.bias
