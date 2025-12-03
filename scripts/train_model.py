#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from robdesign.data import build_xfoil_datasets
from robdesign.models import PressureFNO1d, train_surrogate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FNO surrogate on XFoil Cp data.")
    parser.add_argument("--cache", type=Path, default=Path("data/xfoil_cache.npz"))
    parser.add_argument("--model-out", type=Path, default=Path("models/fno_cp.pt"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--modes", type=int, default=10)
    args = parser.parse_args()

    train_ds, cal_ds, test_ds, grid = build_xfoil_datasets(
        n_train=400, n_cal=100, n_test=100, grid_size=64, seed=args.seed, cache_path=args.cache
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)

    model_out = args.model_out
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model = PressureFNO1d(grid_size=grid.numel(), width=args.width, modes=args.modes)
    train_surrogate(model, train_loader, epochs=args.epochs, lr=args.lr)
    torch.save({"state_dict": model.state_dict(), "grid_size": grid.numel(), "width": args.width, "modes": args.modes}, model_out)
    print(f"Saved model to {model_out}")


if __name__ == "__main__":
    main()
