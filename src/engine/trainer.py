"""Unified PyTorch training and evaluation engine (Member 1)."""

from pathlib import Path
from typing import Any, Dict, Optional
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import compute_classification_metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Evaluate a classification model on a DataLoader.

    Args:
        model: Neural network returning raw logits of shape ``(B, num_classes)``.
        loader: PyTorch DataLoader yielding ``(images, labels)``.
        device: Target device; defaults to model parameter device or CPU.
        num_classes: Number of classes.

    Returns:
        Dictionary matching ``docs/INTERFACE_SPEC.md`` Section 3.4, including
        ``accuracy``, ``macro_f1``, ``confusion_matrix``, ``logits``, and ``targets``.
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    was_training = model.training
    model.eval()

    logits_list = []
    targets_list = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        logits_list.append(logits.detach().cpu().numpy())
        targets_list.append(labels.detach().cpu().numpy())

    if was_training:
        model.train()

    all_logits = np.concatenate(logits_list, axis=0)
    all_targets = np.concatenate(targets_list, axis=0)
    preds = np.argmax(all_logits, axis=1)

    metrics = compute_classification_metrics(
        y_true=all_targets,
        y_pred=preds,
        num_classes=num_classes,
    )
    metrics["logits"] = all_logits
    metrics["targets"] = all_targets
    return metrics


def _build_optimizer(model: nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    lr = float(train_cfg.get("lr", 1.5e-3))
    wd = float(train_cfg.get("weight_decay", 5e-4))
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True
        )
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer '{opt_name}'")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict[str, Any],
    save_path: str,
    device: Optional[torch.device] = None,
    label_smoothing: Optional[float] = None,
    epochs: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train a model with cosine annealing and best validation checkpointing.

    Args:
        model: PyTorch model implementing ``forward(x) -> logits``.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        cfg: Parsed global configuration dictionary.
        save_path: File path to save the best validation ``state_dict``.
        device: Execution device (defaults to CUDA if available else CPU).
        label_smoothing: Override label smoothing epsilon; defaults to config value.
        epochs: Override epoch count; defaults to config value.
        verbose: Whether to print per-epoch progress logs.

    Returns:
        Dictionary matching ``docs/INTERFACE_SPEC.md`` Section 3.4.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg["training"]
    total_epochs = int(epochs if epochs is not None else train_cfg.get("epochs", 15))
    ls = float(
        label_smoothing
        if label_smoothing is not None
        else train_cfg.get("label_smoothing", 0.1)
    )
    grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, train_cfg)

    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_epochs), eta_min=1e-5
        )
    else:
        scheduler = None

    history: Dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    ckpt_file = Path(save_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, total_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += bs

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        current_lr = float(optimizer.param_groups[0]["lr"])

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                v_loss = val_criterion(logits, labels)
                bs = labels.size(0)
                val_loss_sum += float(v_loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_total += bs

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(current_lr)

        if val_acc > best_val_acc:
            best_val_acc = float(val_acc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, ckpt_file)

        if verbose:
            print(
                f"[Epoch {epoch:02d}/{total_epochs:02d}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.6f}"
            )

    train_time_sec = float(time.perf_counter() - t0)
    model.load_state_dict(best_state)

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "train_time_sec": train_time_sec,
        "ckpt_path": str(ckpt_file),
    }
