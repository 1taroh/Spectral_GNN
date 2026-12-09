"""Locate a single current source from LC-ladder voltage phasors."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from spectral_gnn import ComplexTanh, SpectralBasis, SpectralConv
from spectral_gnn.dataset import LCLadder, LCLadderDataset


class NormalizeVoltage(nn.Module):
    def forward(self, voltage):
        scale = voltage.abs().square().mean(dim=(-2, -1), keepdim=True).sqrt()
        return voltage / scale.clamp_min(torch.finfo(voltage.real.dtype).eps)


class PositionLogits(nn.Module):
    def forward(self, features):
        return features.abs().square().squeeze(-1)


def build_model(circuit, hidden_channels=16):
    basis = SpectralBasis(circuit.graph, kind="combinatorial", dtype=torch.complex64)
    return nn.Sequential(
        NormalizeVoltage(),
        SpectralConv(1, hidden_channels, basis, bias=False),
        ComplexTanh(),
        SpectralConv(hidden_channels, 1, basis, bias=False),
        PositionLogits(),
    )


def run_epoch(model, loader, optimizer=None):
    model.train(optimizer is not None)
    total_loss, correct, count = 0., 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for voltage, position in loader:
            logits = model(voltage)
            loss = nn.functional.cross_entropy(logits, position)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(position)
            correct += (logits.argmax(dim=-1) == position).sum().item()
            count += len(position)
    return {"loss": total_loss / count, "accuracy": correct / count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-samples", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frequency", type=float, default=50_000.)
    parser.add_argument("--snr-db", type=float, default=10., help="voltage observation SNR in dB")
    parser.add_argument("--output", type=Path, default=Path("artifacts/source_location"))

    args = parser.parse_args()
    if args.epochs < 1 or args.num_samples < 20 or args.batch_size < 1:
        parser.error("epochs/batch-size must be positive and num-samples must be at least 20")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    circuit = LCLadder(16, args.frequency, 1e-3, 1e-8, 50., 50.)
    dataset = LCLadderDataset(circuit, args.num_samples, target="position",
                              amplitude=(.5, 1.5), phase=(-math.pi, math.pi),
                              seed=args.seed, dtype=torch.complex128, snr_db=args.snr_db)
    train_size, val_size = int(.7 * len(dataset)), int(.15 * len(dataset))
    train, val, test = random_split(
        dataset, [train_size, val_size, len(dataset) - train_size - val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    model = build_model(circuit, args.hidden_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    print(f"f={circuit.frequency:g} Hz, nodes={circuit.num_nodes}, SNR={args.snr_db:g} dB, "
          f"train/val/test={len(train)}/{len(val)}/{len(test)}")

    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train_loader, optimizer)
        validation = run_epoch(model, val_loader)
        history.append({"epoch": epoch, "train": training, "validation": validation})
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            best_state = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} train_loss={training['loss']:.4f} "
                  f"train_acc={training['accuracy']:.2%} "
                  f"val_loss={validation['loss']:.4f} val_acc={validation['accuracy']:.2%}")

    model.load_state_dict(best_state)
    result = run_epoch(model, test_loader)

    print(f"best_epoch={best_epoch}, test_loss={result['loss']:.4f}, test_accuracy={result['accuracy']:.2%}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "circuit": asdict(circuit),
                "hidden_channels": args.hidden_channels, "seed": args.seed, "snr_db": args.snr_db,
                "train_indices": train.indices, "validation_indices": val.indices,
                "test_indices": test.indices}, args.output / "model.pt")
    (args.output / "metrics.json").write_text(
        json.dumps({"snr_db": args.snr_db, "best_epoch": best_epoch, "test": result, "history": history}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
