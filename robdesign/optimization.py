from __future__ import annotations

import numpy as np
import torch
from torch import nn


def drag_direction(params: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Direction weights for drag integration over Cp profile."""
    camber, thickness, aoa_deg, _ = params.unbind(dim=1)
    aoa_scale = 1.0 + 0.1 * aoa_deg.unsqueeze(1)
    camber_shape = 1.0 + 0.5 * camber.unsqueeze(1) * (grid - 0.5)
    thickness_scale = 1.0 + 0.8 * thickness.unsqueeze(1)
    return aoa_scale * camber_shape * thickness_scale


def integrate_drag(direction: torch.Tensor, pressure: torch.Tensor) -> torch.Tensor:
    """Trapezoidal integration over chord direction."""
    return torch.trapz(direction * pressure, dx=1.0 / (pressure.shape[1] - 1), dim=1)


def robust_drag(model: nn.Module, params: torch.Tensor, grid: torch.Tensor, radius: float) -> torch.Tensor:
    """Worst-case drag over L2 ball around predicted Cp field."""
    model.eval()
    with torch.no_grad():
        center = model(params)
    direction = drag_direction(params, grid)
    base = integrate_drag(direction, center)
    return base + radius * torch.linalg.norm(direction, dim=1)


def optimize_params(
    model: nn.Module,
    grid: torch.Tensor,
    radius: float,
    lr: float = 5e-2,
    steps: int = 200,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    w = torch.tensor([[0.05, 0.12, 4.0, 6.0]], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    bounds = torch.tensor([[0.0, 0.08, -4.0, 5.5], [0.12, 0.18, 12.0, 6.5]], dtype=torch.float32)

    for _ in range(steps):
        opt.zero_grad()
        direction = drag_direction(w, grid)
        pred = model(w)
        base = integrate_drag(direction, pred)
        rob_obj = base + radius * torch.linalg.norm(direction, dim=1)
        rob_obj.sum().backward()
        opt.step()
        with torch.no_grad():
            w[:] = torch.max(torch.min(w, bounds[1]), bounds[0])
    final_val = float(robust_drag(model, w, grid, radius))
    return w.detach().cpu().numpy().squeeze(), final_val
