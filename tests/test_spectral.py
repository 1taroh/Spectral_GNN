import unittest

import torch

from spectral_gnn import ComplexReLU, ModTanh, SpectralBasis, SpectralConv, graph_laplacian


class SpectralTests(unittest.TestCase):
    def setUp(self):
        self.a = torch.tensor([[0., 1., 0., 0.], [1., 0., 2., 0.],
                               [0., 2., 0., 0.], [0., 0., 0., 0.]], dtype=torch.float64)

    def test_laplacian_definitions(self):
        degree = self.a.sum(1)
        inv = torch.tensor([1., 1 / 3, 1 / 2, 0.], dtype=torch.float64)
        expected = {
            "combinatorial": torch.diag(degree) - self.a,
            "symmetric_normalized": torch.diag((degree > 0).double()) - inv.sqrt()[:, None] * self.a * inv.sqrt()[None, :],
            "random_walk": torch.diag((degree > 0).double()) - inv[:, None] * self.a,
        }
        for kind, value in expected.items():
            torch.testing.assert_close(graph_laplacian(self.a, kind, dtype=torch.float64), value)

    def test_basis_roundtrip_and_identity_filter(self):
        for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            for kind in ("combinatorial", "symmetric_normalized", "random_walk"):
                with self.subTest(dtype=dtype, kind=kind):
                    basis = SpectralBasis(self.a, kind, dtype=dtype)
                    x = torch.randn(2, 4, 3, dtype=basis.vectors.dtype)
                    torch.testing.assert_close(basis.reconstruct(basis.transform(x)), x)
                    lap = graph_laplacian(self.a, kind, dtype=dtype).to(basis.vectors.dtype)
                    torch.testing.assert_close(lap @ basis.vectors, basis.vectors * basis.eigenvalues, atol=2e-6, rtol=2e-5)
                    conv = SpectralConv(3, 3, basis, bias=False)
                    with torch.no_grad():
                        conv.weight.copy_(torch.eye(3, dtype=x.dtype).expand(4, -1, -1))
                    torch.testing.assert_close(conv(x), x)

    def test_activations(self):
        z = torch.tensor([0, 1 + 2j, -1 - 2j, 1e-6j], dtype=torch.complex128, requires_grad=True)
        torch.testing.assert_close(ComplexReLU()(z), torch.tensor([0, 1 + 2j, 0, 1e-6j], dtype=z.dtype))
        expected = torch.tanh(z.abs()) * torch.exp(1j * z.angle())
        torch.testing.assert_close(ModTanh()(z), expected)
        self.assertTrue(torch.autograd.gradcheck(ModTanh(), (z,)))

    def test_gradient_and_training(self):
        torch.manual_seed(5)
        basis = SpectralBasis(self.a, "random_walk", dtype=torch.complex128)
        model = torch.nn.Sequential(SpectralConv(2, 5, basis), ModTanh(), SpectralConv(5, 2, basis))
        self.assertIs(model[0].basis, model[2].basis)
        x = torch.randn(4, 2, dtype=torch.complex128, requires_grad=True)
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

    def test_invalid_graph(self):
        for a in (torch.ones(2, 3), torch.tensor([[0., 1.], [0., 0.]]),
                  -torch.eye(2), torch.full((2, 2), float("nan"))):
            with self.assertRaises(ValueError):
                SpectralBasis(a)


if __name__ == "__main__":
    unittest.main()
