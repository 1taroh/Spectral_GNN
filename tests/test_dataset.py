import unittest

import torch
from torch.utils.data import DataLoader

from spectral_gnn.dataset import LCLadder, LCLadderDataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        # Simple values make the two-node branch equation independently checkable.
        self.circuit = LCLadder(2, 1 / (2 * torch.pi), 2., 3., 4., 5.)

    def test_admittance(self):
        expected = torch.tensor([[.25 + 2.5j, .5j], [.5j, .2 + 2.5j]], dtype=torch.complex128)
        torch.testing.assert_close(self.circuit.admittance(), expected)

    def test_physics_and_labels(self):
        for dtype in (torch.complex64, torch.complex128):
            dataset = LCLadderDataset(self.circuit, 32, amplitude=(.1, 2.), phase=(-3., 3.), dtype=dtype)
            torch.testing.assert_close(dataset.voltages @ dataset.admittance.T, dataset.currents)
            self.assertTrue(torch.all((dataset.currents != 0).sum(dim=1) == 1))
            torch.testing.assert_close(dataset.currents.abs().argmax(1), dataset.positions)
            self.assertEqual(dataset.voltages.dtype, dtype)
            v, label = next(iter(DataLoader(dataset, batch_size=8)))
            self.assertEqual(v.shape, (8, 2))
            self.assertEqual(label.shape, (8,))

    def test_target_and_reproducibility(self):
        positions = LCLadderDataset(self.circuit, 16, seed=42)
        currents = LCLadderDataset(self.circuit, 16, target="current", seed=42)
        torch.testing.assert_close(positions.voltages, currents.voltages)
        torch.testing.assert_close(currents[0][1], currents.currents[0])
        self.assertEqual(currents[0][1].shape, (2,))
        self.assertEqual(positions[0][1].dtype, torch.int64)

    def test_noise(self):
        for dtype in (torch.complex64, torch.complex128):
            clean = LCLadderDataset(self.circuit, 10000, seed=7, dtype=dtype)
            noisy = LCLadderDataset(self.circuit, 10000, seed=7, dtype=dtype, snr_db=20.)
            repeated = LCLadderDataset(self.circuit, 10000, seed=7, dtype=dtype, snr_db=20.)
            torch.testing.assert_close(noisy.voltages, repeated.voltages)
            torch.testing.assert_close(noisy.clean_voltages, clean.voltages)
            torch.testing.assert_close(noisy.currents, clean.currents)
            torch.testing.assert_close(noisy.positions, clean.positions)
            torch.testing.assert_close(noisy.clean_voltages @ noisy.admittance.T, noisy.currents)
            noise = noisy.voltages - noisy.clean_voltages
            ratio = noise.abs().square().mean() / noisy.clean_voltages.abs().square().mean()
            self.assertAlmostEqual(ratio.item(), .01, delta=.0003)


if __name__ == "__main__":
    unittest.main()
