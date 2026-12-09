"""Single-source phasor data for a series-L, shunt-C ladder."""

from dataclasses import dataclass
import math

import networkx as nx
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class LCLadder:
    """SI units; endpoint resistors and all capacitors connect to ground."""

    num_nodes: int
    frequency: float
    inductance: float
    capacitance: float
    resistance_left: float
    resistance_right: float

    def __post_init__(self):
        if self.num_nodes < 2:
            raise ValueError("num_nodes must be at least 2")
        values = (self.frequency, self.inductance, self.capacitance,
                  self.resistance_left, self.resistance_right)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("frequency and component values must be finite and positive")

    @property
    def graph(self) -> nx.Graph:
        """Signal nodes only; ground is the voltage reference, not a feature node."""
        return nx.path_graph(self.num_nodes)

    def admittance(self, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
        """Y = L_path / (i omega L) + i omega C I + G_endpoints."""
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("admittance dtype must be complex64 or complex128")
        omega = 2 * math.pi * self.frequency
        laplacian = torch.from_numpy(nx.laplacian_matrix(self.graph).toarray()).to(dtype)
        y = laplacian / (1j * omega * self.inductance)
        y += 1j * omega * self.capacitance * torch.eye(self.num_nodes, dtype=dtype)
        y[0, 0] += 1 / self.resistance_left
        y[-1, -1] += 1 / self.resistance_right
        return y


class LCLadderDataset(Dataset):
    """Pairs (v, source position) or (v, J) on one fixed circuit/frequency.

    Voltages and currents have shape (samples, nodes, 1), in volts and amps.
    Position labels are zero-based int64 scalars. Phasors use exp(i omega t).
    Every sample has one nonzero current injection, directed into the node.
    snr_db controls additive circular complex Gaussian voltage noise; None
    disables noise. clean_voltages always retains the ideal solution Yv=J.
    """

    def __init__(self, circuit: LCLadder, num_samples: int, *,
                 target: str = "position", amplitude: tuple[float, float] = (1., 1.),
                 phase: tuple[float, float] = (0., 0.), seed: int = 0,
                 dtype: torch.dtype = torch.complex128, snr_db: float | None = None):
        if target not in ("position", "current"):
            raise ValueError("target must be 'position' or 'current'")
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not (0 < amplitude[0] <= amplitude[1]) or not all(map(math.isfinite, amplitude)):
            raise ValueError("amplitude must be a finite positive (min, max) pair")
        if phase[0] > phase[1] or not all(map(math.isfinite, phase)):
            raise ValueError("phase must be a finite (min, max) pair in radians")
        if snr_db is not None and not math.isfinite(snr_db):
            raise ValueError("snr_db must be finite or None (no noise)")
        self.circuit = circuit
        self.target = target
        self.snr_db = snr_db
        self.admittance = circuit.admittance(dtype)
        generator = torch.Generator().manual_seed(seed)
        real_dtype = self.admittance.real.dtype
        self.positions = torch.randint(circuit.num_nodes, (num_samples,), generator=generator)
        magnitude = torch.empty(num_samples, dtype=real_dtype).uniform_(*amplitude, generator=generator)
        angle = torch.empty(num_samples, dtype=real_dtype).uniform_(*phase, generator=generator)
        currents = torch.zeros(num_samples, circuit.num_nodes, dtype=dtype)
        currents[torch.arange(num_samples), self.positions] = torch.polar(magnitude, angle)
        # Solve all right-hand sides together; Y is fixed throughout the dataset.
        self.clean_voltages = torch.linalg.solve(self.admittance, currents.T).T.unsqueeze(-1).contiguous()
        self.voltages = self.clean_voltages
        if snr_db is not None:
            # E[|noise|^2] = sample mean(|v|^2) / 10^(SNR/10).
            # Complex randn has independent real/imag parts with variance 1/2.
            signal_power = self.clean_voltages.abs().square().mean(dim=(-2, -1), keepdim=True)
            noise_rms = (signal_power * 10 ** (-snr_db / 10)).sqrt()
            noise = torch.randn(self.clean_voltages.shape, dtype=dtype, generator=generator)
            self.voltages = self.clean_voltages + noise_rms * noise
        self.currents = currents.unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, index):
        label = self.positions[index] if self.target == "position" else self.currents[index]
        return self.voltages[index], label


def plot_examples(dataset: LCLadderDataset, count: int = 3):
    """Return a Matplotlib figure with voltage phasors and injected currents."""
    import matplotlib.pyplot as plt

    count = min(count, len(dataset))
    fig, axes = plt.subplots(2, count, figsize=(5 * count, 6), squeeze=False)
    nodes = range(dataset.circuit.num_nodes)
    for index in range(count):
        v = dataset.voltages[index, :, 0].numpy()
        j = dataset.currents[index, :, 0].numpy()
        position = dataset.positions[index].item()
        axes[0, index].plot(nodes, v.real, ".-", label="Re(v)")
        axes[0, index].plot(nodes, v.imag, ".-", label="Im(v)")
        axes[0, index].plot(nodes, abs(v), "--", label="|v|")
        axes[0, index].axvline(position, color="gray", linestyle=":")
        axes[0, index].set(title=f"Sample {index}: source at node {position}", ylabel="Voltage [V]")
        axes[1, index].stem(nodes, j.real, linefmt="C0-", markerfmt="C0o", label="Re(J)")
        axes[1, index].stem(nodes, j.imag, linefmt="C1-", markerfmt="C1x", label="Im(J)")
        axes[1, index].set(xlabel="Node", ylabel="Injected current [A]")
        for ax in axes[:, index]:
            ax.legend()
            ax.grid(alpha=0.3)
    noise_label = "no noise" if dataset.snr_db is None else f"SNR = {dataset.snr_db:g} dB"
    fig.suptitle(f"LC ladder, f = {dataset.circuit.frequency:g} Hz, {noise_label}")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-nodes", type=int, default=16)
    parser.add_argument("--frequency", type=float, default=50_000., help="Hz; omega = 2*pi*f")
    parser.add_argument("--inductance", type=float, default=1e-3, help="H")
    parser.add_argument("--capacitance", type=float, default=1e-8, help="F")
    parser.add_argument("--resistance-left", type=float, default=50., help="ohm")
    parser.add_argument("--resistance-right", type=float, default=50., help="ohm")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--amplitude", type=float, nargs=2, default=(.5, 1.5), metavar=("MIN", "MAX"))
    parser.add_argument("--phase", type=float, nargs=2, default=(-math.pi, math.pi), metavar=("MIN", "MAX"), help="radians")
    parser.add_argument("--target", choices=("position", "current"), default="position")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--snr-db", type=float, default=10., help="voltage observation SNR in dB")
    parser.add_argument("--output", type=Path, default=Path("artifacts/lc_ladder_examples.png"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    circuit = LCLadder(args.num_nodes, args.frequency, args.inductance, args.capacitance,
                       args.resistance_left, args.resistance_right)
    dataset = LCLadderDataset(circuit, args.num_samples, target=args.target,
                              amplitude=tuple(args.amplitude), phase=tuple(args.phase), seed=args.seed,
                              snr_db=args.snr_db)
    figure = plot_examples(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print(f"v: {tuple(dataset.voltages.shape)}, J: {tuple(dataset.currents.shape)}")
    print(f"Saved {args.output}")
    if not args.no_show:
        plt.show()
    plt.close(figure)
