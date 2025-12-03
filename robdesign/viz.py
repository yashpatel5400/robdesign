from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_cp(grid: np.ndarray, true_cp: np.ndarray, pred_cp: Optional[np.ndarray] = None, ax: Optional[plt.Axes] = None):
    """Plot Cp over chord; optionally overlay prediction."""
    ax = ax or plt.subplots()[1]
    ax.plot(grid, true_cp, label="true Cp", color="C0")
    if pred_cp is not None:
        ax.plot(grid, pred_cp, label="pred Cp", color="C1", linestyle="--")
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    return ax
