"""
Rigorous Metric Vectorization for SAR Flood Inundation & Uncertainty Calibration.
Implements IoU, F1, Pixel Accuracy, Precision, Recall, ECE, Brier Score, and AUROC.
"""

from typing import Dict, Optional, Tuple
import numpy as np


def compute_classification_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    valid_mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes strict vectorized confusion matrix classification metrics.
    Args:
        pred: Binary predicted segmentation map (uint8 / bool, 0=Background, 1=Flood).
        target: Ground truth mask (0=Background, 1=Flood, -1=Ignore/NoData).
        valid_mask: Optional boolean mask where True indicates valid evaluation pixels.
    """
    if valid_mask is None:
        valid_mask = (target != -1) & np.isfinite(target)

    p = (pred[valid_mask] == 1)
    y = (target[valid_mask] == 1)

    tp = int(np.count_nonzero(p & y))
    fp = int(np.count_nonzero(p & ~y))
    fn = int(np.count_nonzero(~p & y))
    tn = int(np.count_nonzero(~p & ~y))
    total = tp + fp + fn + tn

    iou = float(tp / max(tp + fp + fn, 1))
    f1 = float((2 * tp) / max(2 * tp + fp + fn, 1))
    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    accuracy = float((tp + tn) / max(total, 1))

    return {
        "flood_iou": iou,
        "flood_f1": f1,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid_pixels": total
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) across B uniform probability bins.
    Formula: ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(probs)

    for i in range(n_bins):
        bin_mask = (probs > bin_limits[i]) & (probs <= bin_limits[i + 1])
        bin_count = np.count_nonzero(bin_mask)
        if bin_count > 0:
            bin_conf = float(np.mean(probs[bin_mask]))
            bin_acc = float(np.mean(labels[bin_mask]))
            ece += (bin_count / total_samples) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Computes Brier Score: mean squared error of probability predictions.
    Formula: Brier = (1 / N) * sum (p_i - y_i)^2
    """
    return float(np.mean((probs - labels) ** 2))


def compute_error_auroc(uncertainty_scores: np.ndarray, errors: np.ndarray) -> float:
    """
    Computes Area Under ROC (AUROC) evaluating the capacity of uncertainty scores
    to discriminate misclassified pixels (error = 1 if pred != target).
    """
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(errors, uncertainty_scores))
    except Exception:
        # Fallback trapezoidal computation if scikit-learn is not available
        sorted_indices = np.argsort(-uncertainty_scores)
        y_sorted = errors[sorted_indices]
        n_pos = np.count_nonzero(y_sorted)
        n_neg = len(y_sorted) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        tpr = np.cumsum(y_sorted) / n_pos
        fpr = np.cumsum(1 - y_sorted) / n_neg
        return float(np.trapz(tpr, fpr))


def compute_uncertainty_metrics(
    probs: np.ndarray,
    uncertainty_scores: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.50,
    valid_mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes comprehensive uncertainty calibration metrics:
    - ECE (Expected Calibration Error)
    - Brier Score
    - Error AUROC
    - Top-10% Predictive Error Concentration Ratio
    """
    if valid_mask is None:
        valid_mask = (target != -1) & np.isfinite(target)

    p = probs[valid_mask].astype(np.float64)
    u = uncertainty_scores[valid_mask].astype(np.float64)
    y = (target[valid_mask] == 1).astype(np.int64)

    binary_pred = (p >= threshold).astype(np.int64)
    errors = (binary_pred != y).astype(np.int64)

    ece = compute_ece(p, y, n_bins=10)
    brier = compute_brier_score(p, y)
    auroc = compute_error_auroc(u, errors)

    # Error concentration in top 10% highest uncertainty pixels
    global_error_rate = float(np.mean(errors))
    cutoff_10 = np.percentile(u, 90.0)
    top10_mask = (u >= cutoff_10)
    top10_error_rate = float(np.mean(errors[top10_mask])) if np.any(top10_mask) else 0.0
    concentration_ratio = top10_error_rate / max(global_error_rate, 1e-6)

    return {
        "ece": ece,
        "brier_score": brier,
        "error_auroc": auroc,
        "global_error_rate": global_error_rate,
        "top10_error_rate": top10_error_rate,
        "top10_error_concentration_ratio": concentration_ratio
    }
