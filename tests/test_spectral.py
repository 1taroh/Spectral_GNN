import unittest

import networkx as nx
import torch

from spectral_gnn import ComplexReLU, ComplexTanh, SpectralBasis, SpectralConv, graph_laplacian


class SpectralTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor([[0., 1., 0., 1.], [1., 0., 2., 0.],
                               [0., 2., 0., 0.], [1., 0., 0., 0.]], dtype=torch.float64)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(4))
        self.graph.add_weighted_edges_from([(0, 1, 1.), (0, 3, 1.), (1, 2, 2.)])

    def test_laplacian_definitions(self):
        a = self.a
        degree = a.sum(1)
        inv = torch.tensor([1 / 2, 1 / 3, 1 / 2, 1.], dtype=torch.float64)
        expected = {
            "combinatorial": torch.diag(degree) - a,
            "symmetric_normalized": torch.diag((degree > 0).double()) - inv.sqrt()[:, None] * a * inv.sqrt()[None, :],
        }
        for kind, value in expected.items():
            torch.testing.assert_close(graph_laplacian(self.graph, kind), value)

    def test_basis_roundtrip_and_identity_filter(self):
        for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            for kind in ("combinatorial", "symmetric_normalized"):
                with self.subTest(dtype=dtype, kind=kind):
                    basis = SpectralBasis(self.graph, kind, dtype=dtype)
                    x = torch.randn(2, 4, dtype=basis.vectors.dtype)
                    torch.testing.assert_close(basis.reconstruct(basis.transform(x)), x)
                    lap = graph_laplacian(self.graph, kind).to(basis.vectors.dtype)
                    torch.testing.assert_close(lap @ basis.vectors, basis.vectors * basis.eigenvalues, atol=2e-6, rtol=2e-5)
                    conv = SpectralConv(basis, bias=False)
                    with torch.no_grad():
                        conv.weight.fill_(1)
                    torch.testing.assert_close(conv(x), x)
                    torch.testing.assert_close(conv(x), torch.stack([conv(row) for row in x]))
                    torch.testing.assert_close(basis.transform(x), (basis.inverse @ x.T).T)

    def test_activations(self):
        z = torch.tensor([0, 1 + 2j, -1 - 2j, 1e-6j], dtype=torch.complex128, requires_grad=True)
        torch.testing.assert_close(ComplexReLU()(z), torch.tensor([0, 1 + 2j, 0, 1e-6j], dtype=z.dtype))
        expected = torch.tanh(z.abs()) * torch.exp(1j * z.angle())
        torch.testing.assert_close(ComplexTanh()(z), expected)
        self.assertTrue(torch.autograd.gradcheck(ComplexTanh(), (z,)))

    def test_connectivity(self):
        disconnected = nx.Graph([(0, 1), (2, 3)])
        isolated = nx.empty_graph(2)
        for kind in ("combinatorial", "symmetric_normalized"):
            for graph in (disconnected, isolated):
                with self.assertRaisesRegex(ValueError, "connected"):
                    graph_laplacian(graph, kind)
            torch.testing.assert_close(graph_laplacian(nx.empty_graph(1), kind).double(), torch.zeros(1, 1, dtype=torch.float64))

    def test_gradient_and_training(self):
        torch.manual_seed(5)
        basis = SpectralBasis(self.graph, dtype=torch.complex128)
        model = torch.nn.Sequential(SpectralConv(basis), ComplexTanh(), SpectralConv(basis))
        self.assertIs(model[0].basis, model[2].basis)
        x = torch.randn(4, dtype=torch.complex128, requires_grad=True)
        target = torch.randn_like(x)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        initial = (model(x) - target).abs().square().mean().item()
        for _ in range(100):
            optimizer.zero_grad()
            loss = (model(x) - target).abs().square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            optimizer.step()
            x.grad = None
        self.assertLess(loss.item(), initial * 0.05)

if __name__ == "__main__":
    unittest.main()
