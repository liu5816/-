"""Standard classification metrics used across training and evaluation."""

from typing import Any, Dict, Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Compute overall and per-class classification metrics.

    Args:
        y_true: Ground-truth integer class labels of shape ``(N,)``.
        y_pred: Predicted integer class labels of shape ``(N,)``.
        num_classes: Total number of classes.

    Returns:
        Dictionary containing ``accuracy``, ``macro_f1``, ``macro_precision``,
        ``macro_recall``, ``per_class_f1``, ``per_class_precision``,
        ``per_class_recall``, and ``confusion_matrix``.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1)),
        "macro_precision": float(np.mean(prec)),
        "macro_recall": float(np.mean(rec)),
        "per_class_f1": [float(v) for v in f1],
        "per_class_precision": [float(v) for v in prec],
        "per_class_recall": [float(v) for v in rec],
        "confusion_matrix": cm.astype(int).tolist(),
    }
