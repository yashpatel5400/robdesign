# robdesign

Robust surrogate-based airfoil design toolkit with conformal calibration and XFoil data generation.

## Layout
- `robdesign/`: package modules
  - `data.py`: sample airfoil params, run XFoil, build cached datasets
  - `models.py`: lightweight 1D FNO surrogate + training helper
  - `calibration.py`: conformal calibration (via `robbuffet`)
  - `optimization.py`: drag integration and robust outer-loop optimizer
  - `viz.py`: simple Cp plotting
- `scripts/`: CLI helpers for data gen, training, calibration, and robust optimization
- `robust_airfoil_demo.py`: end-to-end demo using the modules
- `data/`, `models/`: created at runtime for caches/checkpoints

## Quickstart
Prereqs: `xfoil` binary in PATH (e.g., `brew install xfoil`), Python >=3.9 with torch/numpy/cvxpy/matplotlib, and `robbuffet` for calibration.

1) Generate data (cached to `data/xfoil_cache.npz`):
```
python scripts/generate_data.py --train 400 --cal 100 --test 100 --grid 64 --seed 0
```
2) Train surrogate:
```
python scripts/train_model.py --cache data/xfoil_cache.npz --model-out models/fno_cp.pt
```
3) Calibrate conformal radius:
```
python scripts/calibrate_model.py --cache data/xfoil_cache.npz --model models/fno_cp.pt --alpha 0.1 --out models/calibration.json
```
4) Robust optimize design:
```
python scripts/optimize_design.py --cache data/xfoil_cache.npz --model models/fno_cp.pt --calibration models/calibration.json
```

Or run the integrated demo:
```
python robust_airfoil_demo.py
```

## Notes
- XFoil is used for Cp generation; runs are cached to avoid repeated solver calls.
- Conformal calibration requires `robbuffet`; install from the sibling repo or pip if available.
