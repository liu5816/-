"""Connectionist representation interpretability: Grad-CAM & t-SNE manifold analysis (Member 2)."""

from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN layers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        if target_layer is None:
            raise ValueError("target_layer cannot be None for GradCAM")
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def close(self) -> None:
        """Remove registered forward/backward hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def generate(
        self,
        x_single: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """Compute normalized Grad-CAM heatmap in [0, 1] matching input spatial shape.

        Args:
            x_single: Input image tensor of shape ``(1, 1, H, W)`` or ``(1, H, W)``.
            target_class: Optional class index; defaults to argmax predicted class.

        Returns:
            2D float32 NumPy array of shape ``(H, W)`` with values in ``[0, 1]``.
        """
        if x_single.ndim == 3:
            x_in = x_single.unsqueeze(0)
        elif x_single.ndim == 4 and x_single.shape[0] == 1:
            x_in = x_single
        else:
            raise ValueError(
                f"Expected x_single of shape (1, C, H, W) or (C, H, W), got {tuple(x_single.shape)}"
            )

        device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()

        x_in = x_in.to(device).detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x_in)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, int(target_class)]
        score.backward()

        if was_training:
            self.model.train()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM failed to capture activations or gradients")

        # Global average pool gradients over spatial dims -> channel weights (1, C, 1, 1)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(x_in.shape[2], x_in.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)

        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        return cam_np


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
    max_samples: int = 2000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract penultimate distributed representations via ``model.extract_features``.

    Returns:
        Tuple ``(embeddings, labels)`` with shapes ``(M, D)`` and ``(M,)``.
    """
    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()

    feats_list = []
    labels_list = []
    collected = 0
    for images, labels in loader:
        images = images.to(device)
        feats = model.extract_features(images).detach().cpu().numpy()
        feats_list.append(feats)
        labels_list.append(labels.detach().cpu().numpy())
        collected += len(labels)
        if max_samples > 0 and collected >= max_samples:
            break

    if was_training:
        model.train()

    embeddings = np.concatenate(feats_list, axis=0)
    labels_arr = np.concatenate(labels_list, axis=0)
    if max_samples > 0 and len(labels_arr) > max_samples:
        embeddings = embeddings[:max_samples]
        labels_arr = labels_arr[:max_samples]
    return embeddings, labels_arr


def compute_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    random_state: int = 42,
    perplexity: float = 30.0,
) -> Dict[str, Any]:
    """Project high-dimensional embeddings to 2D via t-SNE and compute Silhouette Score."""
    emb = np.asarray(embeddings, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    n_samples = emb.shape[0]
    eff_perplexity = min(float(perplexity), max(5.0, (n_samples - 1) / 3.0))

    tsne = TSNE(
        n_components=2,
        perplexity=eff_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    coords = tsne.fit_transform(emb)
    sil = (
        float(silhouette_score(emb, lbl))
        if len(np.unique(lbl)) > 1 and n_samples > len(np.unique(lbl))
        else 0.0
    )
    return {
        "coords": coords,
        "labels": lbl,
        "silhouette_score": sil,
    }
