#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from robdesign.calibration import conformal_calibrate
from robdesign.data import build_xfoil_datasets
from robdesign.models import PressureFNO1d


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate conformal radius for the trained surrogate.")
    parser.add_argument("--cache", type=Path, default=Path("data/xfoil_cache.npz"))
    parser.add_argument("--model", type=Path, default=Path("models/fno_cp.pt"))
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("models/calibration.json"))
    args = parser.parse_args()

    _, cal_ds, _, grid = build_xfoil_datasets(
        n_train=400, n_cal=100, n_test=100, grid_size=64, seed=0, cache_path=args.cache
    )
    cal_loader = DataLoader(cal_ds, batch_size=args.batch, shuffle=False)

    state = torch.load(args.model, map_location="cpu")
    model = PressureFNO1d(grid_size=state["grid_size"], width=state["width"], modes=state["modes"])
    model.load_state_dict(state["state_dict"])

    _, radius = conformal_calibrate(model, cal_loader, alpha=args.alpha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"alpha": args.alpha, "radius": radius}))
    print(f"Saved calibration radius={radius:.4f} to {args.out}")


if __name__ == "__main__":
    main()
