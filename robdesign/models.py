from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.utils.data import DataLoader


class SpectralConv1d(nn.Module):
    """1D spectral convolution using the first `modes` Fourier modes."""

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1 / (in_channels * out_channels)
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes))

    def compl_mul1d(self, input: torch.Tensor, weight_real: torch.Tensor, weight_imag: torch.Tensor) -> torch.Tensor:
        ir, ii = input.real, input.imag
        out_real = torch.einsum("bik,iok->bok", ir, weight_real) - torch.einsum("bik,iok->bok", ii, weight_imag)
        out_imag = torch.einsum("bik,iok->bok", ir, weight_imag) + torch.einsum("bik,iok->bok", ii, weight_real)
        return torch.complex(out_real, out_imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(
            x.size(0),
            self.out_channels,
            x_ft.size(-1),
            device=x.device,
            dtype=torch.cfloat,
        )
        k = min(self.modes, x_ft.size(-1))
        out_ft[:, :, :k] = self.compl_mul1d(x_ft[:, :, :k], self.weight_real[..., :k], self.weight_imag[..., :k])
        return torch.fft.irfft(out_ft, n=x.size(-1), dim=-1)


class PressureFNO1d(nn.Module):
    """Simple 1D FNO surrogate mapping airfoil params -> Cp profile over chord."""

    def __init__(self, grid_size: int, width: int = 64, modes: int = 12):
        super().__init__()
        self.grid_size = grid_size
        in_feats = 5  # 4 params + 1 coordinate channel
        self.fc0 = nn.Linear(in_feats, width)
        self.spectral1 = SpectralConv1d(width, width, modes)
        self.conv1 = nn.Conv1d(width, width, kernel_size=1)
        self.spectral2 = SpectralConv1d(width, width, modes)
        self.conv2 = nn.Conv1d(width, width, kernel_size=1)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, 1)

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        b = params.size(0)
        grid = torch.linspace(0, 1, self.grid_size, device=params.device).unsqueeze(0).repeat(b, 1)
        feats = torch.cat([params.unsqueeze(1).repeat(1, self.grid_size, 1), grid.unsqueeze(-1)], dim=-1)
        x = self.fc0(feats)
        x = x.permute(0, 2, 1)
        x1 = self.spectral1(x) + self.conv1(x)
        x1 = torch.relu(x1)
        x2 = self.spectral2(x1) + self.conv2(x1)
        x2 = torch.relu(x2)
        x2 = x2.permute(0, 2, 1)
        x2 = torch.relu(self.fc1(x2))
        out = self.fc2(x2).squeeze(-1)
        return out


def train_surrogate(
    model: nn.Module,
    loader: DataLoader,
    epochs: int = 120,
    lr: float = 2e-3,
    device: Optional[torch.device] = None,
) -> None:
    device = device or torch.device("cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
