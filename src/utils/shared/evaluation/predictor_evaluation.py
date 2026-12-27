"""Save per-input calibration scores and report metrics for each decision rule."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from src.utils.shared import (
    calculate_ece_for_all_classes,
    calculate_roc_metrics,
    plot_calibration_curve,
    plot_roc_curve,
)


def predictor_evaluation(args, predictor):
    container = predictor.predictor_container
    labels = np.asarray(container.base_results.true_labels, dtype=int)
    probabilities = np.asarray(container.base_results.probabilities, dtype=float)
    decisions = vars(container.classifier_results)
    output = Path(args.test_folder)

    with (output / "calibration_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "true_label", *decisions,
                         *[f"probability_{i}" for i in range(args.n_classes + 1)]])
        for row, (label, scores) in enumerate(zip(labels, probabilities)):
            writer.writerow([row, label, *[values[row] for values in decisions.values()], *scores])

    metrics = []
    for name, values in decisions.items():
        predictions = np.asarray(values)
        valid = predictions != args.n_classes
        for cohort, subset in (("all", np.ones(len(labels), dtype=bool)), ("valid", valid)):
            y, pred, scores = labels[subset], predictions[subset], probabilities[subset]
            row = dict(decision_rule=name, cohort=cohort, samples=len(y),
                       coverage_pct=100 * float(subset.mean()) if len(subset) else 0.0,
                       accuracy_pct=None, ece_classwise=None, auroc=None, auprc_pos=None, auprc_neg=None)
            metrics.append(row)
            if not len(y):
                continue

            row["accuracy_pct"] = 100 * float(accuracy_score(y, pred))
            matrix = confusion_matrix(y, pred, labels=list(range(args.n_classes + 1)))
            args.pgea_logger.info("%s (%s) accuracy %.4f%%\\n%s", name, cohort, row["accuracy_pct"], matrix)
            row["ece_classwise"] = calculate_ece_for_all_classes(args, y, scores)
            plot_name = f"{name}_{cohort}_probs"
            plot_calibration_curve(args, y, scores, name_plot=plot_name)
            if len(np.unique(y)) == args.n_classes:
                row.update(calculate_roc_metrics(args, y, scores))
                plot_roc_curve(args, y, scores, name_plot=plot_name)

    with (output / "calibration_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
