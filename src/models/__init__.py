"""Unified model registry and factory (Member 2).

Integrates Member 1's baseline models (when present) and Member 2's MS-ECA-ResNet
under a single ``build_model(name, num_classes=10, **kwargs)`` interface.
"""

from typing import Dict, List, Type
import torch.nn as nn

from src.models.ms_eca_resnet import MSECAResNet

try:
    from src.models.baselines import BASELINE_REGISTRY
except ImportError:  # Allows standalone testing on Branch 2 before Branch 1 is merged
    BASELINE_REGISTRY: Dict[str, Type[nn.Module]] = {}


MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    **BASELINE_REGISTRY,
    "ms_eca_resnet": MSECAResNet,
}


def list_available_models() -> List[str]:
    """Return sorted list of registered model identifiers."""
    return list(MODEL_REGISTRY.keys())


def build_model(name: str, num_classes: int = 10, **kwargs) -> nn.Module:
    """Instantiate a registered neural network by name.

    Args:
        name: Model key, e.g. ``"mlp"``, ``"lenet5"``, ``"plain_cnn"``,
            ``"ds_cnn"``, ``"resnet_light"``, or ``"ms_eca_resnet"``.
        num_classes: Number of target output classes.
        **kwargs: Model-specific keyword arguments (e.g. ``width_mult``,
            ``use_multiscale``, ``use_eca``, ``use_residual``, ``dropout``).

    Returns:
        Instantiated ``nn.Module`` conforming to ``docs/INTERFACE_SPEC.md``.
    """
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models: {list_available_models()}"
        )
    return MODEL_REGISTRY[key](num_classes=num_classes, **kwargs)
