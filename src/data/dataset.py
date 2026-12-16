"""Fashion-MNIST data loading, stratified splitting, and augmentation pipeline."""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import urllib.request
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


CLASS_NAMES: List[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

CLASS_NAMES_ZH: List[str] = [
    "T恤/上衣",
    "长裤",
    "套头衫",
    "连衣裙",
    "外套",
    "凉鞋",
    "衬衫",
    "运动鞋",
    "包袋",
    "短靴",
]

FASHION_MIRRORS: List[str] = [
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]

FASHION_FILES: List[str] = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def _ensure_fashion_mnist_raw(root: Path) -> None:
    """Download raw Fashion-MNIST gzip files using resilient mirrors if missing."""
    raw_dir = root / "FashionMNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in FASHION_FILES:
        gz_path = raw_dir / fname
        raw_path = raw_dir / fname[:-3]
        if gz_path.exists() or raw_path.exists():
            continue
        last_err = None
        for mirror in FASHION_MIRRORS:
            url = mirror + fname
            try:
                urllib.request.urlretrieve(url, gz_path)
                last_err = None
                break
            except Exception as exc:  # pragma: no cover - network dependent
                last_err = exc
        if last_err is not None:
            raise RuntimeError(
                f"Failed to download {fname} from all mirrors: {last_err}"
            )


def build_transforms(
    mean: float = 0.2860,
    std: float = 0.3530,
    use_aug: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Construct training and evaluation image transform pipelines."""
    if use_aug:
        train_tf = transforms.Compose(
            [
                transforms.RandomCrop(28, padding=2, padding_mode="reflect"),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,)),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), value=0.0),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((mean,), (std,)),
            ]
        )

    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,)),
        ]
    )
    return train_tf, eval_tf


def stratified_split_indices(
    targets: np.ndarray,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministically split sample indices into stratified train/val sets."""
    rng = np.random.RandomState(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    for cls in np.unique(targets):
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_indices.extend(cls_idx[:n_val].tolist())
        train_indices.extend(cls_idx[n_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def load_fashion_mnist_datasets(
    cfg: Dict[str, Any],
    use_aug: bool = True,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Return stratified (train_dataset, val_dataset, test_dataset) for Fashion-MNIST."""
    data_cfg = cfg["data"]
    root = Path(data_cfg.get("root", "./data"))
    mean = float(data_cfg.get("mean", 0.2860))
    std = float(data_cfg.get("std", 0.3530))
    val_ratio = float(data_cfg.get("val_ratio", 0.1))
    seed = int(cfg.get("seed", 42))

    _ensure_fashion_mnist_raw(root)
    train_tf, eval_tf = build_transforms(mean=mean, std=std, use_aug=use_aug)

    full_train_aug = datasets.FashionMNIST(
        root=str(root), train=True, download=True, transform=train_tf
    )
    full_train_eval = datasets.FashionMNIST(
        root=str(root), train=True, download=False, transform=eval_tf
    )
    test_dataset = datasets.FashionMNIST(
        root=str(root), train=False, download=True, transform=eval_tf
    )

    targets = np.asarray(full_train_aug.targets, dtype=np.int64)
    train_idx, val_idx = stratified_split_indices(
        targets, val_ratio=val_ratio, seed=seed
    )

    train_dataset = Subset(full_train_aug, train_idx)
    val_dataset = Subset(full_train_eval, val_idx)
    return train_dataset, val_dataset, test_dataset


def get_dataloaders(
    cfg: Dict[str, Any],
    use_aug: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build standard PyTorch DataLoaders for train, validation, and test splits.

    Contract (docs/INTERFACE_SPEC.md):
        - Batches yield ``(images, labels)`` with shapes ``(B, 1, 28, 28)``
          (``torch.float32``) and ``(B,)`` (``torch.int64``).
    """
    train_ds, val_ds, test_ds = load_fashion_mnist_datasets(cfg, use_aug=use_aug)
    data_cfg = cfg["data"]
    batch_size = int(data_cfg.get("batch_size", 128))
    num_workers = int(data_cfg.get("num_workers", 0))
    seed = int(cfg.get("seed", 42))

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader
