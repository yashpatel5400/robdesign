"""
Robust surrogate-based airfoil design toolkit.

Modules:
- data: sample airfoil params and generate Cp profiles via XFoil.
- models: lightweight 1D FNO surrogate and training helpers.
- calibration: conformal calibration wrappers (requires robbuffet).
- optimization: drag integration and robust outer-loop optimizer.
- viz: quick Matplotlib plots for Cp profiles.
"""

from .data import build_xfoil_datasets, ensure_xfoil, sample_params
from .models import PressureFNO1d, train_surrogate
from .calibration import conformal_calibrate
from .optimization import drag_direction, integrate_drag, optimize_params, robust_drag

__all__ = [
    "build_xfoil_datasets",
    "ensure_xfoil",
    "sample_params",
    "PressureFNO1d",
    "train_surrogate",
    "conformal_calibrate",
    "drag_direction",
    "integrate_drag",
    "robust_drag",
    "optimize_params",
]
