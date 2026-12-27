"""Calibration-table metrics, explicitly matching the legacy paper utilities."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_ece(targets, scores, bins=10):
    targets, scores = np.asarray(targets), np.asarray(scores)
    edges = np.linspace(0, 1, bins+1)
    total = 0.
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (scores > lower) & (scores <= upper)
        if mask.any():
            total += mask.mean() * abs(targets[mask].mean()-scores[mask].mean())
    return float(total)


def compute_metrics(rows, n_classes):
    if not rows:
        raise ValueError("Empty metrics input")
    y = np.asarray([r["true_label"] for r in rows], dtype=int)
    probabilities = np.asarray([r["probabilities"] for r in rows], dtype=float)
    if probabilities.shape != (len(y), n_classes+1) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid distribution shape or non-finite values")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Invalid distribution")
    if np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("Invalid true label")
    # Same (lower, upper] classwise bins as plotting_reliability.py.
    ece = np.mean([binary_ece(y == c, probabilities[:, c]) for c in range(n_classes)])
    present = [c for c in range(n_classes) if np.any(y == c) and np.any(y != c)]
    if len(present) != n_classes:
        raise ValueError("Every class needs positive and negative examples for the requested AUC")
    if n_classes == 2:
        auc = roc_auc_score(y, probabilities[:, 1])
        positive_ap = average_precision_score(y, probabilities[:, 1])
        # Match the original utility, retaining its complement convention.
        negative_ap = average_precision_score(1-y, 1-probabilities[:, 1])
        negative_class_ap = average_precision_score(1-y, probabilities[:, 0])
    else:
        auc = np.mean([roc_auc_score(y == c, probabilities[:, c]) for c in range(n_classes)])
        positive_ap = negative_ap = negative_class_ap = None
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = predictions == y
    top_ece = binary_ece(correctness, confidence)
    fixed_predictions = np.asarray([r["vote_prediction"] for r in rows], dtype=int)
    fixed_support = probabilities[np.arange(len(rows)), fixed_predictions]
    result = {
        "n": len(rows), "ece_classwise": float(ece), "auroc": float(auc),
        "auprc_pos": float(positive_ap) if positive_ap is not None else None,
        "auprc_neg": float(negative_ap) if negative_ap is not None else None,
        "auprc_neg_using_class0": float(negative_class_ap) if negative_class_ap is not None else None,
        "ece_top_label": float(top_ece),
        "ece_fixed_vote": binary_ece(fixed_predictions == y, fixed_support),
        "accuracy_pct": float(100*correctness.mean()),
        "effective_output_pct": float(100*np.mean(predictions < n_classes)),
        "fixed_vote_accuracy_pct": float(100*np.mean(fixed_predictions == y)),
        "fixed_vote_effective_output_pct": float(100*np.mean(fixed_predictions < n_classes)),
        "complete_guess_pct": 100*sum(r["parsed_guess_count"] >= r["k"] for r in rows)/len(rows),
        "complete_confidence_pct": 100*sum(r["parsed_confidence_count"] >= r["k"] for r in rows)/len(rows),
    }
    return result
