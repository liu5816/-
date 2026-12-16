"""MS-ECA-ResNet: Multi-Scale Efficient Channel Attention Residual Network (Member 2).

Combines:
1. Multi-scale depthwise separable feature extraction (3x3 fine + dilated 3x3 global context).
2. Dimensionless Efficient Channel Attention (ECA) with adaptive 1D kernel size.
3. Residual identity/projection shortcuts for stable gradient propagation.
4. Full ablation switches (``use_multiscale``, ``use_eca``, ``use_residual``, ``width_mult``).
"""

import math
from typing import Dict, Optional
import torch
import torch.nn as nn


def _make_divisible(v: float, divisor: int = 8, min_val: int = 16) -> int:
    new_v = max(min_val, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


class ECALayer(nn.Module):
    """Efficient Channel Attention without dimensionality reduction.

    Computes adaptive 1D convolution kernel size:
        k = odd( |(log2(C) + b) / gamma| )
    """

    def __init__(self, channels: int, gamma: float = 2.0, b: float = 1.0) -> None:
        super().__init__()
        t = int(abs((math.log2(max(2, channels)) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        k = max(3, k)
        self.kernel_size = k
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()
        self.last_attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, 1, 1) -> (B, 1, C)
        y = self.gap(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)
        self.last_attention_weights = y.detach()
        return x * y


class MultiScaleDWConv(nn.Module):
    """Multi-scale depthwise convolution capturing local & wider spatial context."""

    def __init__(
        self,
        channels: int,
        stride: int = 1,
        use_multiscale: bool = True,
    ) -> None:
        super().__init__()
        self.use_multiscale = bool(use_multiscale)
        self.branch_local = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )
        if self.use_multiscale:
            # Dilated 3x3 (dilation=2) provides an effective 5x5 receptive field
            # with the same parameter budget as a 3x3 depthwise filter.
            self.branch_context = nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    stride=stride,
                    padding=2,
                    dilation=2,
                    groups=channels,
                    bias=False,
                ),
                nn.BatchNorm2d(channels),
            )
        else:
            self.branch_context = None
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch_local(x)
        if self.branch_context is not None:
            out = out + self.branch_context(x)
        return self.act(out)


class MSECAResBlock(nn.Module):
    """Core residual block combining multi-scale DWConv, PWConv, ECA, and shortcut."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_multiscale: bool = True,
        use_eca: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_residual = bool(use_residual)

        self.dw1 = MultiScaleDWConv(
            in_ch, stride=stride, use_multiscale=use_multiscale
        )
        self.pw1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.dw2 = MultiScaleDWConv(
            out_ch, stride=1, use_multiscale=use_multiscale
        )
        self.pw2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.eca = ECALayer(out_ch) if use_eca else nn.Identity()

        if self.use_residual:
            if stride != 1 or in_ch != out_ch:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
            else:
                self.shortcut = nn.Identity()
        else:
            self.shortcut = None

        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw1(x)
        h = self.pw1(h)
        h = self.dw2(h)
        h = self.pw2(h)
        h = self.eca(h)
        if self.shortcut is not None:
            h = h + self.shortcut(x)
        return self.out_act(h)


class MSECAResNet(nn.Module):
    """Lightweight Multi-Scale ECA Residual Network for 28x28 visual sorting.

    Strictly implements the unified model contract in ``docs/INTERFACE_SPEC.md``:
    - ``forward(x) -> logits (B, num_classes)``
    - ``extract_features(x) -> embeddings (B, D)``
    - ``get_cam_target_layer() -> nn.Module``
    """

    def __init__(
        self,
        num_classes: int = 10,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        use_multiscale: bool = True,
        use_eca: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.width_mult = float(width_mult)
        self.use_multiscale = bool(use_multiscale)
        self.use_eca = bool(use_eca)
        self.use_residual = bool(use_residual)

        c0 = _make_divisible(32 * width_mult)
        c1 = _make_divisible(64 * width_mult)
        c2 = _make_divisible(128 * width_mult)

        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.stage1 = MSECAResBlock(
            c0, c1, stride=2,
            use_multiscale=use_multiscale,
            use_eca=use_eca,
            use_residual=use_residual,
        )
        self.stage2 = MSECAResBlock(
            c1, c2, stride=2,
            use_multiscale=use_multiscale,
            use_eca=use_eca,
            use_residual=use_residual,
        )
        self.stage3 = MSECAResBlock(
            c2, c2, stride=1,
            use_multiscale=use_multiscale,
            use_eca=use_eca,
            use_residual=use_residual,
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(c2, num_classes)
        self.feature_dim = c2

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.gap(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.dropout(self.extract_features(x))
        return self.classifier(feat)

    def get_cam_target_layer(self) -> nn.Module:
        """Return the final spatial convolutional block output for Grad-CAM."""
        return self.stage3.pw2[0]

    def get_eca_weights(self) -> Dict[str, torch.Tensor]:
        """Return latest cached ECA channel weights from each stage (for analysis)."""
        weights: Dict[str, torch.Tensor] = {}
        for name, stage in [
            ("stage1", self.stage1),
            ("stage2", self.stage2),
            ("stage3", self.stage3),
        ]:
            if isinstance(stage.eca, ECALayer) and stage.eca.last_attention_weights is not None:
                weights[name] = stage.eca.last_attention_weights.squeeze(-1).squeeze(-1)
        return weights
