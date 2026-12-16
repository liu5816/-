"""Industrial visual corruption suite for robustness evaluation.

Supports three deterministic corruption families matching docs/INTERFACE_SPEC.md:
- ``gaussian_noise``: additive sensor noise in pixel space [0, 1]
- ``occlusion``: random square cutout masking (simulating conveyor/item overlap)
- ``brightness_contrast``: illumination shift and contrast drift
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import math
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.data.dataset import _ensure_fashion_mnist_raw


VALID_CORRUPTIONS = ("gaussian_noise", "occlusion", "brightness_contrast")


def apply_gaussian_noise(
    img_01: torch.Tensor,
    sigma: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise with standard deviation ``sigma`` in [0, 1]."""
    if sigma <= 0.0:
        return img_01.clone()
    noise = torch.randn(img_01.shape, generator=generator, dtype=img_01.dtype) * float(sigma)
    return torch.clamp(img_01 + noise, 0.0, 1.0)


def apply_random_occlusion(
    img_01: torch.Tensor,
    area_ratio: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Zero out a square patch covering approximately ``area_ratio`` of the image."""
    out = img_01.clone()
    if area_ratio <= 0.0:
        return out
    _, h, w = out.shape
    side = max(1, min(h, int(round(math.sqrt(float(area_ratio) * h * w)))))
    top = int(torch.randint(0, max(1, h - side + 1), (1,), generator=generator).item())
    left = int(torch.randint(0, max(1, w - side + 1), (1,), generator=generator).item())
    out[:, top : top + side, left : left + side] = 0.0
    return out


def apply_brightness_contrast(
    img_01: torch.Tensor,
    shift: float,
) -> torch.Tensor:
    """Apply illumination shift and mild contrast attenuation in [0, 1]."""
    contrast = max(0.5, 1.0 - 0.5 * abs(float(shift)))
    centered = (img_01 - 0.5) * contrast + 0.5 + float(shift)
    return torch.clamp(centered, 0.0, 1.0)


class CorruptedDataset(Dataset):
    """Wraps a raw [0, 1] Tensor dataset with deterministic per-index corruption."""

    def __init__(
        self,
        base_dataset: Dataset,
        corruption_type: str,
        severity: float,
        mean: float = 0.2860,
        std: float = 0.3530,
        seed: int = 42,
    ) -> None:
        if corruption_type not in VALID_CORRUPTIONS:
            raise ValueError(
                f"Unknown corruption_type '{corruption_type}'. "
                f"Expected one of {VALID_CORRUPTIONS}."
            )
        self.base_dataset = base_dataset
        self.corruption_type = corruption_type
        self.severity = float(severity)
        self.mean = float(mean)
        self.std = float(std)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_01, label = self.base_dataset[idx]
        if not isinstance(img_01, torch.Tensor):
            img_01 = transforms.ToTensor()(img_01)

        gen = torch.Generator()
        gen.manual_seed(self.seed * 100003 + int(idx))

        if self.corruption_type == "gaussian_noise":
            corrupted = apply_gaussian_noise(img_01, self.severity, gen)
        elif self.corruption_type == "occlusion":
            corrupted = apply_random_occlusion(img_01, self.severity, gen)
        else:
            corrupted = apply_brightness_contrast(img_01, self.severity)

        normalized = (corrupted - self.mean) / self.std
        return normalized.to(torch.float32), int(label)


def get_corrupted_test_loader(
    corruption_type: str,
    severity: float,
    cfg: Dict[str, Any],
) -> DataLoader:
    """Create a deterministic corrupted Fashion-MNIST test DataLoader.

    Args:
        corruption_type: One of ``"gaussian_noise"``, ``"occlusion"``,
            ``"brightness_contrast"``.
        severity: Corruption intensity parameter.
        cfg: Parsed configuration dictionary from ``configs/default.yaml``.
    """
    data_cfg = cfg["data"]
    root = Path(data_cfg.get("root", "./data"))
    mean = float(data_cfg.get("mean", 0.2860))
    std = float(data_cfg.get("std", 0.3530))
    batch_size = int(data_cfg.get("batch_size", 128))
    num_workers = int(data_cfg.get("num_workers", 0))
    seed = int(cfg.get("seed", 42))

    _ensure_fashion_mnist_raw(root)
    base_test = datasets.FashionMNIST(
        root=str(root),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    corrupted_ds = CorruptedDataset(
        base_dataset=base_test,
        corruption_type=corruption_type,
        severity=severity,
        mean=mean,
        std=std,
        seed=seed,
    )
    return DataLoader(
        corrupted_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
