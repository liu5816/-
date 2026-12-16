"""Model complexity (Params, MACs/FLOPs, Size) and CPU latency profiler (Member 2)."""

from typing import Dict, Tuple
import time
import numpy as np
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def estimate_macs(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 1, 28, 28),
) -> int:
    """Estimate multiply-accumulate operations (MACs) via forward hooks.

    Accurately accounts for grouped/depthwise Conv2d, 1D Conv (ECA), and Linear layers.
    """
    total_macs = [0]
    hooks = []

    def conv2d_hook(module: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        _, out_c, out_h, out_w = out.shape
        kh, kw = module.kernel_size
        in_c_per_group = module.in_channels // module.groups
        macs = out_c * out_h * out_w * in_c_per_group * kh * kw
        total_macs[0] += int(macs)

    def conv1d_hook(module: nn.Conv1d, _inp, out: torch.Tensor) -> None:
        _, out_c, out_l = out.shape
        (kl,) = module.kernel_size
        in_c_per_group = module.in_channels // module.groups
        macs = out_c * out_l * in_c_per_group * kl
        total_macs[0] += int(macs)

    def linear_hook(module: nn.Linear, _inp, out: torch.Tensor) -> None:
        total_macs[0] += int(module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.randn(*input_size, device=device)
            model(dummy)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return int(total_macs[0])


def profile_model(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 1, 28, 28),
    batch_size: int = 64,
    runs: int = 30,
    warmup: int = 5,
) -> Dict[str, float]:
    """Profile parameter count, MACs, model storage size, and CPU inference latency.

    Returns:
        Dictionary matching ``docs/INTERFACE_SPEC.md`` Section 3.5.
    """
    params = count_parameters(model)
    model_size_mb = float(params * 4 / (1024.0 * 1024.0))

    was_training = model.training
    orig_device = next(model.parameters()).device
    cpu_device = torch.device("cpu")
    model.to(cpu_device)
    model.eval()

    try:
        macs = estimate_macs(model, input_size=input_size)

        # Single-sample latency (Batch = 1)
        x_single = torch.randn(1, *input_size[1:], device=cpu_device)
        with torch.no_grad():
            for _ in range(warmup):
                model(x_single)
            times_b1 = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(x_single)
                times_b1.append((time.perf_counter() - t0) * 1000.0)

        # Batch throughput & latency
        x_batch = torch.randn(batch_size, *input_size[1:], device=cpu_device)
        with torch.no_grad():
            for _ in range(warmup):
                model(x_batch)
            times_batch = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(x_batch)
                times_batch.append((time.perf_counter() - t0) * 1000.0)
    finally:
        model.to(orig_device)
        if was_training:
            model.train()

    lat_b1_mean = float(np.mean(times_b1))
    lat_b1_std = float(np.std(times_b1))
    lat_batch_mean = float(np.mean(times_batch))
    fps_batch = float(batch_size / (lat_batch_mean / 1000.0)) if lat_batch_mean > 0 else 0.0

    return {
        "params": int(params),
        "macs": int(macs),
        "flops": int(2 * macs),
        "model_size_mb": model_size_mb,
        "latency_b1_ms": lat_b1_mean,
        "latency_b1_std": lat_b1_std,
        "latency_b64_ms": lat_batch_mean,
        "fps_b64": fps_batch,
    }
