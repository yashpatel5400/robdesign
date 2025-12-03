"""
End-to-end demo: generate XFoil Cp data, train FNO surrogate, conformally calibrate, and run robust design optimization.

Run: python robust_airfoil_demo.py
Requires: xfoil binary in PATH, torch, numpy, cvxpy, robbuffet (for calibration).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from robdesign.calibration import conformal_calibrate
from robdesign.data import build_xfoil_datasets
from robdesign.models import PressureFNO1d, train_surrogate
from robdesign.optimization import drag_direction, integrate_drag, optimize_params


def main() -> None:
    cache_path = Path("data/xfoil_cache.npz")
    train_ds, cal_ds, test_ds, grid = build_xfoil_datasets(
        n_train=400, n_cal=100, n_test=100, grid_size=64, seed=0, cache_path=cache_path
    )

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    cal_loader = DataLoader(cal_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = PressureFNO1d(grid_size=grid.numel(), width=48, modes=10)
    train_surrogate(model, train_loader)

    calib, radius = conformal_calibrate(model, cal_loader, alpha=0.1)
    Path("models").mkdir(exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "grid_size": grid.numel(), "width": 48, "modes": 10},
        Path("models/fno_cp.pt"),
    )
    Path("models/calibration.json").write_text(json.dumps({"alpha": 0.1, "radius": radius}))

    # Evaluate nominal vs robust drag errors on test set.
    nom_errs, rob_errs = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            pred = model(xb)
            direction = drag_direction(xb, grid)
            nom = integrate_drag(direction, pred)
            true_drag = integrate_drag(direction, yb)
            rob = nom + radius * torch.linalg.norm(direction, dim=1)
            nom_errs.append((nom - true_drag).abs())
            rob_errs.append((rob - true_drag).abs())
    nom_mae = torch.cat(nom_errs).mean().item()
    rob_mae = torch.cat(rob_errs).mean().item()

    best_w, best_val = optimize_params(model, grid, radius)
    print(f"Conformal radius (alpha=0.1): {radius:.4f}")
    print(f"Test MAE (nominal drag): {nom_mae:.4f}")
    print(f"Test MAE (robust drag upper bound): {rob_mae:.4f}")
    print(f"Robust-optimal params [camber, thickness, aoa_deg, log10(Re)]: {best_w}")
    print(f"Robust drag objective at optimum: {best_val:.4f}")


if __name__ == "__main__":
    main()
