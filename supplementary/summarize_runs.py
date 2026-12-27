#!/usr/bin/env python3
"""Validate metered runs and summarize paired cohorts; never ingest history CSVs."""
import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = []
    for folder in args.runs:
        config = json.loads((folder / "config.json").read_text())
        complete = json.loads((folder / "COMPLETE.json").read_text())
        data = rows(folder / "results.csv")
        samples = json.loads((folder / "samples.json").read_text())
        generations = [json.loads(line) for line in (folder / "generations.jsonl").read_text().splitlines()]
        assert complete["samples"] == len(data) == len(samples), f"incomplete rows: {folder}"
        assert len(data) == len({r["sample_id"] for r in data}), f"duplicate sample ids: {folder}"
        counts = Counter(g["sample_id"] for g in generations)
        input_tokens = Counter()
        output_tokens = Counter()
        for g in generations:
            input_tokens[g["sample_id"]] += g["input_tokens"]
            output_tokens[g["sample_id"]] += g["output_tokens"]
        for r in data:
            sid = int(r["sample_id"])
            calls = int(r["actual_model_calls"])
            assert calls == counts[sid] and calls <= config["call_budget"], f"call accounting mismatch: {folder}/{sid}"
            assert int(r["input_tokens"]) == input_tokens[sid], f"input token mismatch: {folder}/{sid}"
            assert int(r["output_tokens"]) == output_tokens[sid], f"output token mismatch: {folder}/{sid}"
            if r["first_valid_success_calls"]:
                assert r["result_type"] == "Successful", f"invalid first success: {folder}/{sid}"
                assert 2 < int(r["first_valid_success_calls"]) <= calls
                assert float(r["angular_similarity"]) >= config["angular_threshold"]
                assert int(r["perturbed_output"]) < len(config["labels"])
                assert r["perturbed_output"] != r["ground_truth_output"]
        assert complete["calls"] == len(generations) == sum(int(r["actual_model_calls"]) for r in data)
        identity = {s["sample_id"]: (s["text"], s["label"]) for s in samples}
        records.append((folder, config, data, identity))
    reference = records[0]
    for folder, config, data, identity in records[1:]:
        assert identity == reference[3], f"sample cohorts differ: {folder}"
        for key in ["protocol", "model", "task", "sample_seed", "offset", "call_budget", "candidates", "max_positions", "k", "angular_threshold", "temperature", "precision", "seed", "prefix_stage", "index_order"]:
            assert config[key] == reference[1][key], f"uncontrolled {key}: {folder}"
    eligible_sets = [{r["sample_id"] for r in data if r["original_output"] == r["ground_truth_output"]} for _, _, data, _ in records]
    common = set.intersection(*eligible_sets)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    budget_rows = []
    budgets = sorted({2, 10, 20, reference[1]["call_budget"]})
    budgets = [b for b in budgets if b <= reference[1]["call_budget"]]
    for folder, config, data, _ in records:
        attempted = [r for r in data if r["original_output"] == r["ground_truth_output"]]
        paired = [r for r in data if r["sample_id"] in common]
        n_success = sum(r["result_type"] == "Successful" for r in attempted)
        paired_success = sum(r["result_type"] == "Successful" for r in paired)
        summaries.append({"run": str(folder), "prefix": config["prefix"], "transformation": config["transformation"],
                          "smoke_only": config["smoke"], "samples": len(data), "eligible": len(attempted),
                          "successful": n_success, "asr_pct": 100*n_success/len(attempted) if attempted else None,
                          "common_eligible": len(common), "common_successful": paired_success,
                          "common_asr_pct": 100*paired_success/len(common) if common else None,
                          "calls_max": max(int(r["actual_model_calls"]) for r in data),
                          "calls_mean_eligible": statistics.mean(int(r["actual_model_calls"]) for r in attempted) if attempted else None,
                          "input_tokens_total": sum(int(r["input_tokens"]) for r in data),
                          "output_tokens_total": sum(int(r["output_tokens"]) for r in data)})
        if config["index_order"] == "random":
            for budget in budgets:
                successes = sum(bool(r["first_valid_success_calls"]) and int(r["first_valid_success_calls"]) <= budget for r in paired)
                budget_rows.append({"prefix": config["prefix"], "transformation": config["transformation"],
                                    "budget_actual_calls": budget, "common_eligible": len(common),
                                    "observed_successful_by_budget": successes,
                                    "observed_asr_pct": 100*successes/len(common) if common else None})
    for name, table in [("summary.csv", summaries), ("observed_budget_checkpoints.csv", budget_rows)]:
        if table:
            with (args.output / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    lines = ["# 新协议运行核验", "", "已逐样本核对生成记录、调用上限、token 数与结果行；多版本使用相同样本及共同原始正确集合。", "",
             "预算检查点来自完整轨迹中已观察到的首次有效成功，不替代在各预算下独立运行的验证。只保证自动句级约束与标签翻转，不代表人工语义审查通过。", "",
             "这些运行标记为 smoke 时，只用于小规模协议与流程验证，不能写成正式消融结论。", "",
             "|提示|变换|样本数|进入攻击|成功数|共同正确样本|共同成功数|每样本最大实际调用|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"|{r['prefix']}|{r['transformation']}|{r['samples']}|{r['eligible']}|{r['successful']}|{r['common_eligible']}|{r['common_successful']}|{r['calls_max']}|")
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"runs_verified": len(records), "common_eligible": len(common), "smoke_only": all(c["smoke"] for _, c, _, _ in records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
