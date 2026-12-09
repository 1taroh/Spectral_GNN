import torch
from torch import nn


class ComplexReLU(nn.Module):
    """Apply ReLU separately to real and imaginary components."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if not z.is_complex():
            return torch.relu(z)
        return torch.complex(torch.relu(z.real), torch.relu(z.imag))


class ComplexTanh(nn.Module):
    """tanh(|z|) exp(i arg(z)), with a differentiable extension at zero."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        radius = z.abs()
        small = radius < 1e-3
        # Avoid evaluating 0/0 even on the unselected branch of where.
        safe_radius = torch.where(small, torch.ones_like(radius), radius)
        ratio = torch.tanh(safe_radius) / safe_radius
        series = 1 - radius.square() / 3 + 2 * radius.pow(4) / 15
        return z * torch.where(small, series, ratio)
