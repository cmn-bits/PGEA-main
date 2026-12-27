#!/usr/bin/env python3
"""Audit historical CSVs without importing models or modifying source results.

The recorded num_queries counts candidate evaluations, NOT generation calls,
tokens, or the first successful query. No budget curve is inferred from it.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


LABELS = {"sst2": ["negative", "positive"], "ag_news": ["world", "sports", "business", "sci/tech"], "strategyQA": ["false", "true"]}


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def mean(values):
    return statistics.mean(values) if values else None


def wilson(successes, total):
    """95% binomial interval; sample uncertainty, not across-seed variance."""
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return 100 * (center - radius), 100 * (center + radius)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(rows, classes=None):
    counts = Counter(row["result_type"] for row in rows)
    attempted = [r for r in rows if r["result_type"] in ("Successful", "Failed")]
    success = [r for r in attempted if r["result_type"] == "Successful"]
    correct = sum(r["original_output"] == r["ground_truth_output"] for r in rows)
    after_correct = sum(r["perturbed_output"] == r["ground_truth_output"] for r in rows)
    q = [number(r.get("num_queries")) for r in attempted]
    q = [v for v in q if v is not None and v >= 0]
    qs = [number(r.get("num_queries")) for r in success]
    qs = [v for v in qs if v is not None and v >= 0]
    low, high = wilson(len(success), len(attempted))
    identities = [(r["original_text"], r["ground_truth_output"]) for r in rows]
    result = {
        "rows": len(rows), "successful": len(success), "failed": counts["Failed"],
        "skipped": counts["Skipped"], "eligible": len(attempted),
        "asr_pct": 100 * len(success) / len(attempted) if attempted else None,
        "asr_wilson95_low_pct": low, "asr_wilson95_high_pct": high,
        "clean_accuracy_all_rows_pct": 100 * correct / len(rows) if rows else None,
        "after_accuracy_all_rows_pct": 100 * after_correct / len(rows) if rows else None,
        "candidate_evaluations_mean_all_eligible": mean(q),
        "candidate_evaluations_mean_success": mean(qs),
        "candidate_evaluations_median_success": statistics.median(qs) if qs else None,
        "candidate_evaluations_max": max(q) if q else None,
        "rows_with_recorded_evaluations_gt500": sum(v > 500 for v in q),
        "duplicate_input_label_rows": len(identities) - len(set(identities)),
        "status_vs_clean_correct_mismatches": sum(
            (r["result_type"] in ("Successful", "Failed")) !=
            (r["original_output"] == r["ground_truth_output"]) for r in rows),
    }
    if classes is not None:
        orig_null = sum(number(r["original_output"]) == classes for r in rows)
        valid = [r for r in rows if number(r["original_output"]) in range(classes)]
        valid_success = [r for r in success if number(r["perturbed_output"]) in range(classes)]
        result.update({
            "original_null_count": orig_null,
            "original_null_pct": 100 * orig_null / len(rows) if rows else None,
            "valid_original_count": len(valid),
            "clean_accuracy_conditioned_on_valid_pct": 100 * sum(r["original_output"] == r["ground_truth_output"] for r in valid) / len(valid) if valid else None,
            "successful_with_invalid_final_label": len(success) - len(valid_success),
            "valid_label_asr_pct": 100 * len(valid_success) / len(attempted) if attempted else None,
        })
    for key in ("original_perplexity", "attack_perplexity", "attack_use_score", "num_words_perturbed"):
        values = [number(r.get(key)) for r in success]
        if key == "attack_use_score":
            values = [v for v in values if v is not None and 0 <= v <= 1]
        elif "perplexity" in key:
            values = [v for v in values if v is not None and v > 0]
        else:
            values = [v for v in values if v is not None and v >= 0]
        result[key + "_mean_success"] = mean(values)
        result[key + "_valid_success_count"] = len(values)
    return result


def support_groups(model, task, rows):
    eligible = [r for r in rows if r["result_type"] in ("Successful", "Failed")
                and number(r.get("original_score")) is not None and 0 <= number(r["original_score"]) <= 1]
    eligible.sort(key=lambda r: 1 - float(r["original_score"]))
    groups = []
    for i in range(4):
        chunk = eligible[i*len(eligible)//4:(i+1)*len(eligible)//4]
        if not chunk:
            continue
        successful = sum(r["result_type"] == "Successful" for r in chunk)
        low, high = wilson(successful, len(chunk))
        groups.append({"model": model, "task": task, "support_quartile_low_to_high": i+1,
                       "samples": len(chunk), "successful": successful,
                       "support_min": min(1-float(r["original_score"]) for r in chunk),
                       "support_max": max(1-float(r["original_score"]) for r in chunk),
                       "asr_pct": 100*successful/len(chunk),
                       "wilson95_low_pct": low, "wilson95_high_pct": high})
    return groups



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="TextAttack CSV file")
    parser.add_argument("--task", required=True, choices=LABELS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.csv)
    required = {"original_text", "result_type", "ground_truth_output", "original_output", "perturbed_output"}
    if not rows or not required.issubset(rows[0]):
        parser.error("Expected a nonempty TextAttack CSV with prediction and label columns.")
    summary = {"model": args.model, "task": args.task,
               "sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
               **stats(rows, len(LABELS[args.task]))}
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "summary.csv", [summary])
    groups = support_groups(args.model, args.task, rows)
    if groups:
        write_csv(args.output / "support_strata.csv", groups)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
