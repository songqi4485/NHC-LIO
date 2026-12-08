# -*- coding: utf-8 -*-
"""NHC-Net：论文 Fig. 2 的卷积网络（输入 10×9 去偏置 IMU，输出体坐标系速度）。

结构（论文 II-B）：
    Conv2d(1→32, 1×1) + BN + ReLU
    Conv2d(32→64, 3×3) + BN + ReLU
    Conv2d(64→128, 2×2) + BN + ReLU
    Flatten → Linear(→100) + ReLU + Dropout(0.2)
             → Linear(100→50) + ReLU + Dropout(0.2)
             → Linear(50→2)  [v_lat, v_up]

论文未明确的细节（padding/stride/展平方式）按工程选择固定（见 docs/models/）：
    - Conv1: kernel 1×1, padding 0 → 10×9
    - Conv2: kernel 3×3, padding 1 → 10×9
    - Conv3: kernel 2×2, padding 0 → 9×8 → Flatten = 128×9×8 = 9216
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class NHCNetConfig:
    """网络结构参数（全部由 main() 显式给出）。"""

    window_size: int          # 10
    channels: int             # 9
    conv_channels: tuple[int, int, int]
    conv_kernels: tuple[int, int, int]
    conv_paddings: tuple[int, int, int]
    fc_dims: tuple[int, int]
    output_dim: int           # 2
    dropout: float            # 0.2


class NHCNet(nn.Module):
    """NHC-Net 主体。"""

    def __init__(self, config: NHCNetConfig) -> None:
        super().__init__()
        self._config = config
        c1, c2, c3 = config.conv_channels
        k1, k2, k3 = config.conv_kernels
        p1, p2, p3 = config.conv_paddings

        self.conv1 = nn.Conv2d(1, c1, kernel_size=k1, padding=p1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=k2, padding=p2)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=k3, padding=p3)
        self.bn3 = nn.BatchNorm2d(c3)
        self.relu = nn.ReLU(inplace=True)

        # 展平维度按固定公式推导（避免在 forward 里动态推断，保证 ONNX 静态形状）
        h, w = config.window_size, config.channels
        h1, w1 = h + 2 * p1 - k1 + 1, w + 2 * p1 - k1 + 1
        h2, w2 = h1 + 2 * p2 - k2 + 1, w1 + 2 * p2 - k2 + 1
        h3, w3 = h2 + 2 * p3 - k3 + 1, w2 + 2 * p3 - k3 + 1
        if min(h1, w1, h2, w2, h3, w3) <= 0:
            raise ValueError(f"卷积配置导致特征图非法：{(h1, w1)} → {(h2, w2)} → {(h3, w3)}")
        self.flatten_dim = c3 * h3 * w3

        f1, f2 = config.fc_dims
        self.fc1 = nn.Linear(self.flatten_dim, f1)
        self.drop1 = nn.Dropout(config.dropout)
        self.fc2 = nn.Linear(f1, f2)
        self.drop2 = nn.Dropout(config.dropout)
        self.fc3 = nn.Linear(f2, config.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, 1, 10, 9) 或 (B, 10, 9)。返回 (B, 2)。"""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.dim() != 4:
            raise ValueError(f"输入应为 (B,1,W,C)，实际 {tuple(x.shape)}")
        if x.shape[1] != 1 or x.shape[2] != self._config.window_size or x.shape[3] != self._config.channels:
            raise ValueError(
                f"输入形状与配置不符：期望 (B,1,{self._config.window_size},{self._config.channels})，"
                f"实际 {tuple(x.shape)}"
            )
        z = self.relu(self.bn1(self.conv1(x)))
        z = self.relu(self.bn2(self.conv2(z)))
        z = self.relu(self.bn3(self.conv3(z)))
        z = z.flatten(start_dim=1)
        z = self.drop1(self.relu(self.fc1(z)))
        z = self.drop2(self.relu(self.fc2(z)))
        return self.fc3(z)


def count_parameters(model: nn.Module) -> int:
    """可训练参数总量。"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
