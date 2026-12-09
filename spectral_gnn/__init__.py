"""Dense spectral convolutions for fixed, undirected graphs."""

from .activations import ComplexReLU, ModTanh
from .spectral import SpectralBasis, SpectralConv, graph_laplacian

__all__ = ["ComplexReLU", "ModTanh", "SpectralBasis", "SpectralConv", "graph_laplacian"]
