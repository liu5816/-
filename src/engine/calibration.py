"""Post-hoc temperature scaling, ECE calibration metrics, and selective rejection (Member 2)."""

from typing import Any, Dict, List, Sequence
import numpy as np
import torch
import torch.nn as nn


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax on a 2D NumPy logit array."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class TemperatureScaler:
    """Single-parameter post-hoc Temperature Scaling probability calibrator.

    Optimizes scalar T > 0 on a held-out validation set by minimizing Negative
    Log-Likelihood (NLL) via L-BFGS without changing top-1 class predictions.
    """

    def __init__(self, init_temp: float = 1.0) -> None:
        if init_temp <= 0:
            raise ValueError("init_temp must be positive")
        self.temperature: float = float(init_temp)

    def fit(
        self,
        val_logits: np.ndarray,
        val_targets: np.ndarray,
        max_iter: int = 50,
    ) -> float:
        """Fit optimal temperature scalar T* on validation logits and labels.

        Returns:
            Fitted positive temperature ``T*``.
        """
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        targets_t = torch.tensor(val_targets, dtype=torch.long)

        log_temp = nn.Parameter(
            torch.tensor([float(np.log(self.temperature))], dtype=torch.float32)
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS(
            [log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
            loss = criterion(logits_t / temp, targets_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        return self.temperature

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        """Divide raw logits by fitted temperature."""
        return np.asarray(logits, dtype=np.float64) / self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated class probabilities of shape ``(N, C)``."""
        return softmax_numpy(self.calibrate_logits(logits))


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), NLL, Brier score, and bin stats.

    Args:
        probs: Predicted probability matrix of shape ``(N, C)``.
        targets: Integer ground-truth labels of shape ``(N,)``.
        n_bins: Number of uniform confidence intervals in [0, 1].

    Returns:
        Dictionary with ``ece``, ``nll``, ``brier``, ``bin_accs``,
        ``bin_confs``, and ``bin_counts``.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == targets_arr).astype(np.float64)

    # NLL & multi-class Brier score
    eps = 1e-12
    true_probs = np.clip(probs_arr[np.arange(n_samples), targets_arr], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))
    one_hot = np.eye(n_classes, dtype=np.float64)[targets_arr]
    brier = float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs: List[float] = []
    bin_confs: List[float] = []
    bin_counts: List[int] = []
    ece = 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        bin_counts.append(count)
        if count > 0:
            avg_acc = float(np.mean(accuracies[mask]))
            avg_conf = float(np.mean(confidences[mask]))
            ece += (count / n_samples) * abs(avg_acc - avg_conf)
            bin_accs.append(avg_acc)
            bin_confs.append(avg_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)

    return {
        "ece": float(ece),
        "nll": nll,
        "brier": brier,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }


def evaluate_selective_prediction(
    probs: np.ndarray,
    targets: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70),
) -> List[Dict[str, float]]:
    """Evaluate selective classification (risk-coverage trade-off) for sorting rejection.

    Samples with maximum confidence below the coverage quantile threshold are routed
    to human inspection; accuracy and error risk are computed on accepted samples.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    confidences = np.max(probs_arr, axis=1)
    preds = np.argmax(probs_arr, axis=1)
    correct = (preds == targets_arr).astype(np.float64)

    order = np.argsort(-confidences)  # Descending confidence
    sorted_conf = confidences[order]
    sorted_corr = correct[order]
    n = len(targets_arr)

    results: List[Dict[str, float]] = []
    for cov in coverages:
        cov_f = float(np.clip(cov, 1.0 / max(1, n), 1.0))
        k = max(1, int(round(cov_f * n)))
        accepted_acc = float(np.mean(sorted_corr[:k]))
        threshold = float(sorted_conf[k - 1])
        results.append(
            {
                "coverage": cov_f,
                "actual_coverage": float(k / n),
                "threshold": threshold,
                "selective_acc": accepted_acc,
                "risk": float(1.0 - accepted_acc),
            }
        )
    return results
