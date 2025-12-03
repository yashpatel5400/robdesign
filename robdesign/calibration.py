from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader

try:
    from robbuffet import L2Score, SplitConformalCalibrator
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "robbuffet is required for conformal calibration. Install from your checkout or pip install robbuffet."
    ) from exc


def conformal_calibrate(
    model: torch.nn.Module,
    cal_loader: DataLoader,
    alpha: float = 0.1,
    device: Optional[torch.device] = None,
) -> Tuple[SplitConformalCalibrator, float]:
    device = device or torch.device("cpu")
    model.to(device)
    score_fn = L2Score()
    cal = SplitConformalCalibrator(model, score_fn, cal_loader, device=device)
    q = cal.calibrate(alpha=alpha)
    return cal, q
