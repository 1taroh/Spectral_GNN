import torch
from torch import nn

from spectral_gnn import ModTanh, SpectralBasis, SpectralConv


def main():
    """Fit complex node signals on a small fixed graph."""
    torch.manual_seed(0)
    adjacency = torch.tensor([[0., 1., 0.], [1., 0., 2.], [0., 2., 0.]])
    basis = SpectralBasis(adjacency, "random_walk", dtype=torch.complex128)
    model = nn.Sequential(
        SpectralConv(2, 8, basis),
        ModTanh(),
        SpectralConv(8, 1, basis),
    )
    x = torch.randn(3, 2, dtype=torch.complex128)
    target = torch.tensor([[1 + 1j], [-1j], [-1 + 0.5j]], dtype=x.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    for step in range(201):
        optimizer.zero_grad()
        loss = (model(x) - target).abs().square().mean()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            print(f"step={step:3d} loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
