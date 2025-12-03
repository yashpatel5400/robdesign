from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


def sample_params(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample (camber, thickness, aoa_deg, log10(Re))."""
    camber = rng.uniform(0.0, 0.12, size=n)
    thickness = rng.uniform(0.08, 0.18, size=n)
    aoa = rng.uniform(-4.0, 12.0, size=n)
    log_re = rng.uniform(5.5, 6.5, size=n)
    return np.stack([camber, thickness, aoa, log_re], axis=1)


def ensure_xfoil() -> str:
    exe = shutil.which("xfoil")
    if exe is None:
        raise RuntimeError("xfoil binary not found in PATH. Install via `brew install xfoil` or your package manager.")
    return exe


def _naca_code(camber: float, thickness: float) -> str:
    m = int(round(camber * 100))
    p = 4  # 0.4 chord
    t = int(round(thickness * 100))
    m = max(0, min(m, 15))
    t = max(5, min(t, 20))
    return f"{m:02d}{p}{t:02d}"


def run_xfoil_case(
    camber: float,
    thickness: float,
    aoa_deg: float,
    log_re: float,
    grid_size: int,
    exe: Optional[str] = None,
    timeout: int = 10,
) -> Optional[np.ndarray]:
    exe = exe or ensure_xfoil()
    re = 10 ** log_re
    naca = _naca_code(camber, thickness)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cp_out = td_path / "cp.out"
        commands = f"""
NACA {naca}
PANE
OPER
VISC {re:.0f}
ITER 200
ALFA {aoa_deg:.2f}
CPWR {cp_out}

QUIT
"""
        try:
            subprocess.run([exe], input=commands.encode(), cwd=td_path, capture_output=True, check=True, timeout=timeout)
        except Exception:
            return None
        if not cp_out.exists():
            return None
        try:
            data = np.loadtxt(cp_out)
        except Exception:
            return None
    if data.ndim != 2 or data.shape[1] < 2:
        return None
    x = data[:, 0]
    cp = data[:, 1]
    order = np.argsort(x)
    x_sorted = x[order]
    cp_sorted = cp[order]
    grid = np.linspace(0.0, 1.0, grid_size)
    cp_interp = np.interp(grid, x_sorted, cp_sorted)
    return cp_interp.astype(np.float32)


def build_xfoil_datasets(
    n_train: int,
    n_cal: int,
    n_test: int,
    grid_size: int,
    seed: int,
    cache_path: Optional[Path] = None,
) -> Tuple[TensorDataset, TensorDataset, TensorDataset, torch.Tensor]:
    cache_file = cache_path or Path("data/xfoil_cache.npz")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    total = n_train + n_cal + n_test
    if cache_file.exists():
        data = np.load(cache_file)
        params = data["params"]
        cps = data["cps"]
        if params.shape[0] >= total and cps.shape[0] >= total:
            grid = torch.linspace(0.0, 1.0, grid_size)
            return (
                TensorDataset(torch.tensor(params[:n_train], dtype=torch.float32), torch.tensor(cps[:n_train])),
                TensorDataset(torch.tensor(params[n_train : n_train + n_cal], dtype=torch.float32), torch.tensor(cps[n_train : n_train + n_cal])),
                TensorDataset(torch.tensor(params[-n_test:], dtype=torch.float32), torch.tensor(cps[-n_test:])),
                grid,
            )
    rng = np.random.default_rng(seed)
    exe = ensure_xfoil()
    params_list = []
    cp_list = []
    attempts = 0
    while len(params_list) < total and attempts < total * 10:
        attempts += 1
        p = sample_params(1, rng)[0]
        cp = run_xfoil_case(float(p[0]), float(p[1]), float(p[2]), float(p[3]), grid_size, exe=exe)
        if cp is None or np.any(~np.isfinite(cp)):
            continue
        params_list.append(p)
        cp_list.append(cp)
    if len(params_list) < total:
        raise RuntimeError(f"Failed to generate enough XFoil samples ({len(params_list)}/{total}).")
    params_arr = np.stack(params_list, axis=0)
    cps_arr = np.stack(cp_list, axis=0)
    np.savez(cache_file, params=params_arr, cps=cps_arr)
    grid = torch.linspace(0.0, 1.0, grid_size)
    return (
        TensorDataset(torch.tensor(params_arr[:n_train], dtype=torch.float32), torch.tensor(cps_arr[:n_train])),
        TensorDataset(torch.tensor(params_arr[n_train : n_train + n_cal], dtype=torch.float32), torch.tensor(cps_arr[n_train : n_train + n_cal])),
        TensorDataset(torch.tensor(params_arr[-n_test:], dtype=torch.float32), torch.tensor(cps_arr[-n_test:])),
        grid,
    )
