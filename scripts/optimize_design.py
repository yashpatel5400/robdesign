#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from robdesign.data import build_xfoil_datasets
from robdesign.models import PressureFNO1d
from robdesign.optimization import optimize_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Robust outer-loop optimization for airfoil params.")
    parser.add_argument("--cache", type=Path, default=Path("data/xfoil_cache.npz"))
    parser.add_argument("--model", type=Path, default=Path("models/fno_cp.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("models/calibration.json"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _, _, _, grid = build_xfoil_datasets(
        n_train=400, n_cal=100, n_test=100, grid_size=64, seed=0, cache_path=args.cache
    )
    state = torch.load(args.model, map_location="cpu")
    model = PressureFNO1d(grid_size=state["grid_size"], width=state["width"], modes=state["modes"])
    model.load_state_dict(state["state_dict"])
    calib = json.loads(args.calibration.read_text())
    radius = float(calib["radius"])

    best_w, best_val = optimize_params(model, grid, radius, lr=args.lr, steps=args.steps, seed=args.seed)
    print("Robust-optimal params [camber, thickness, aoa_deg, log10(Re)]:", best_w)
    print(f"Robust drag objective at optimum: {best_val:.4f}")


if __name__ == "__main__":
    main()
