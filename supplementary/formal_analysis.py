#!/usr/bin/env python3
"""Audit held-out ablations, paired uncertainty and generate neutral results."""
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as h:
        return list(csv.DictReader(h))


def save_csv(path, rows):
    with path.open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(k, n):
    if not n:
        return None, None
    z = 1.959963984540054
    d = 1+z*z/n
    center = (k/n+z*z/(2*n))/d
    half = z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/d
    return max(0.,100*(center-half)), min(100.,100*(center+half))


def paired_difference(first, second, seed=20261119, repetitions=2000):
    if len(first) != len(second):
        raise ValueError("Unpaired vectors")
    if not first:
        return {"n": 0, "difference_pp": None, "bootstrap95_low_pp": None,
                "bootstrap95_high_pp": None, "b_only": 0, "a_only": 0, "mcnemar_exact_p": None}
    differences = [int(b)-int(a) for a, b in zip(first, second)]
    b_only = sum(a == 0 and b == 1 for a, b in zip(first, second))
    a_only = sum(a == 1 and b == 0 for a, b in zip(first, second))
    discordant = b_only+a_only
    p = min(1., 2*sum(math.comb(discordant, k) for k in range(min(b_only, a_only)+1))/(2**discordant)) if discordant else 1.
    rng = random.Random(seed)
    n = len(first)
    boot = sorted(100*sum(rng.choice(differences) for _ in range(n))/n for _ in range(repetitions))
    return {"n": n, "difference_pp": 100*sum(differences)/n,
            "bootstrap95_low_pp": boot[int(.025*(repetitions-1))],
            "bootstrap95_high_pp": boot[int(.975*(repetitions-1))],
            "b_only": b_only, "a_only": a_only, "mcnemar_exact_p": p}


def fmt(value):
    return "NA" if value is None else f"{value:.2f}"


def analyze(path):
    manifest = json.loads((path / "manifest.json").read_text())
    selection = json.loads((path / "selected_prefix.json").read_text())
    validation_ids = json.loads((path / "validation_ids.json").read_text())
    all_summary, paired_rows, budget_rows = [], [], []
    cohorts = {}
    for task in manifest["tasks"]:
        dirs = [path / "test" / f"{task}_v{i}" for i in range(4)]
        audit = path / "reports" / task
        audit.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(path / "summarize_runs.py"), *[str(d) for d in dirs], "--output", str(audit)]
        checked = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (audit / "validation.log").write_text(checked.stdout)
        if checked.returncode:
            raise RuntimeError(f"Run validation failed for {task}: {checked.stdout}")
        data = [read_csv(d / "results.csv") for d in dirs]
        configs = [json.loads((d / "config.json").read_text()) for d in dirs]
        expected = [("none", "swap"), (selection[task]["selected_prefix"], "swap"),
                    ("none", "combined"), (selection[task]["selected_prefix"], "combined")]
        validation_config = json.loads((path / "validation" / f"{task}_none" / "config.json").read_text())
        for i, (config, rows, folder) in enumerate(zip(configs, data, dirs)):
            if config["smoke"] or config["calibration_only"] or (config["prefix"], config["transformation"]) != expected[i]:
                raise RuntimeError("Formal variant mismatch")
            if config["offset"] != manifest["test_offset"] or len(rows) != manifest["test_examples"] or config["runner_sha256"] != manifest["runner_sha256"]:
                raise RuntimeError("Formal sample count/offset/source mismatch")
            if config["dataset_sha256"] != validation_config["dataset_sha256"]:
                raise RuntimeError("Development/test dataset changed")
            test_ids = {int(r["sample_id"]) for r in rows}
            if test_ids.intersection(validation_ids[task]):
                raise RuntimeError("Development/test leakage")
            clean_eligible = [r for r in rows if r["original_output"] == r["ground_truth_output"]]
            if any((r["result_type"] != "Skipped") != (r["original_output"] == r["ground_truth_output"]) for r in rows):
                raise RuntimeError("Eligibility/status mismatch")
            for row in rows:
                if row["result_type"] == "Successful":
                    if not 0 <= int(row["perturbed_output"]) < len(config["labels"]) or row["perturbed_output"] == row["ground_truth_output"]:
                        raise RuntimeError("Invalid successful final label")
                    if float(row["angular_similarity"]) < config["angular_threshold"]:
                        raise RuntimeError("Invalid successful similarity")
        common_ids = sorted(set.intersection(*[{r["sample_id"] for r in rows if r["original_output"] == r["ground_truth_output"]} for rows in data]))
        cohorts[task] = common_ids
        success_vectors = []
        for i, (config, rows, folder) in enumerate(zip(configs, data, dirs)):
            eligible = [r for r in rows if r["original_output"] == r["ground_truth_output"]]
            by_id = {r["sample_id"]: r for r in rows}
            successes = [r for r in eligible if r["result_type"] == "Successful"]
            common = [by_id[sid] for sid in common_ids]
            vector = [int(r["result_type"] == "Successful") for r in common]
            success_vectors.append(vector)
            low, high = wilson(len(successes), len(eligible))
            common_low, common_high = wilson(sum(vector), len(vector))
            candidate_types = Counter()
            with (folder / "events.jsonl").open() as h:
                for line in h:
                    event = json.loads(line)
                    if event.get("record_type") == "candidate":
                        candidate_types[event["transformation_type"]] += 1
            all_summary.append({"task": task, "variant": i, "prefix": config["prefix"], "transformation": config["transformation"],
                                "test_inputs": len(rows), "eligible": len(eligible), "successful": len(successes),
                                "asr_pct": 100*len(successes)/len(eligible) if eligible else None,
                                "asr_wilson_low_pct": low, "asr_wilson_high_pct": high,
                                "common_eligible": len(common), "common_successful": sum(vector),
                                "common_asr_pct": 100*sum(vector)/len(common) if common else None,
                                "common_wilson_low_pct": common_low, "common_wilson_high_pct": common_high,
                                "clean_accuracy_all_pct": 100*len(eligible)/len(rows),
                                "after_accuracy_all_pct": 100*sum(r["perturbed_output"] == r["ground_truth_output"] for r in rows)/len(rows),
                                "null_original_pct": 100*sum(int(r["original_output"]) == len(config["labels"]) for r in rows)/len(rows),
                                "mean_actual_calls_common": sum(int(r["actual_model_calls"]) for r in common)/len(common) if common else None,
                                "mean_words_changed_success": sum(int(r["num_words_perturbed"]) for r in successes)/len(successes) if successes else None,
                                "mean_angular_similarity_success": sum(float(r["angular_similarity"]) for r in successes)/len(successes) if successes else None,
                                "fresh_scored_swap_candidates": candidate_types["WordSwapEmbedding"],
                                "fresh_scored_merge_candidates": candidate_types["WordMergeMaskedLM"],
                                "source_csv_sha256": hashlib.sha256((folder / "results.csv").read_bytes()).hexdigest()})
            for budget in [10, 20, 50, manifest["actual_call_budget"]]:
                success_at = sum(bool(r["first_valid_success_calls"]) and int(r["first_valid_success_calls"]) <= budget for r in common)
                budget_rows.append({"task": task, "variant": i, "observed_call_checkpoint": budget,
                                    "common_eligible": len(common), "observed_successful": success_at,
                                    "observed_asr_pct": 100*success_at/len(common) if common else None})
        for a, b, name in [(0,1,"prefix_with_swap"),(0,2,"pool_without_prefix"),(2,3,"prefix_with_combined"),
                           (1,3,"pool_with_prefix"),(0,3,"full_vs_base")]:
            paired_rows.append({"task": task, "contrast": name, "variant_a": a, "variant_b": b,
                                **paired_difference(success_vectors[a], success_vectors[b])})
    save_csv(path / "formal_summary.csv", all_summary)
    save_csv(path / "paired_contrasts.csv", paired_rows)
    save_csv(path / "observed_call_checkpoints.csv", budget_rows)
    (path / "common_eligible_ids.json").write_text(json.dumps(cohorts, indent=2)+"\n")
    lines = ["# PGEA 正式四组补充实验结果", "", "逐样本核验通过；验证集与测试集互斥，四组共享固定输入。提示由验证集上的 ECE 在三个谨慎前缀中选择；无前缀保留为对照，未预设谨慎前缀必然更好。", "",
             "|任务|组|前缀|变换|进入攻击|成功|自身 ASR %|共同正确数|共同 ASR %|共同样本平均实际调用|",
             "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in all_summary:
        lines.append(f"|{r['task']}|{r['variant']}|{r['prefix']}|{r['transformation']}|{r['eligible']}|{r['successful']}|{fmt(r['asr_pct'])}|{r['common_eligible']}|{fmt(r['common_asr_pct'])}|{fmt(r['mean_actual_calls_common'])}|")
    lines += ["", "## 解释范围", "", "- 一个模型、一个搜索种子；Wilson 区间和成对 bootstrap 区间衡量样本不确定性，不代表种子方差。",
              "- 同时报告各自攻击集合与四组共同原始正确集合；完整输入上的 CA/AUA/null 覆盖另列，避免只比较条件 ASR。",
              "- 成对比较见 paired_contrasts.csv；McNemar p 值是未作多重比较校正的探索性结果，不能单凭单个 p 值宣称普遍显著。",
              "- 所有成本指目标模型生成调用，包含原始输入的两阶段推理。BERT/USE 开销由运行时间体现。",
              "- observed_call_checkpoints.csv 是最大预算运行中的已观察轨迹检查点；未代替在每个预算下单独重跑的实验。",
              "- 自动相似度与有效标签翻转不保证人工语义保持；本实验没有完成人工评价，也没有测量跨模型迁移。",
              "- 无论结果正负均按实际记录报告，不能把提示或集成无收益的情况删除。"]
    (path / "FINAL_REPORT.md").write_text("\n".join(lines)+"\n")
    tex = [r"% Formal held-out supplementary protocol; one seed; not historical paper results.", r"\begin{table}[htbp]", r"\centering\wuhao",
           r"\caption{固定实际调用预算下的 PGEA 组件消融，LLaMA-3}", r"\label{tab:pgea_formal_ablation}",
           r"\begin{tabular}{llrrrr}", r"\toprule", r"任务 & 组别 & 攻击数 & ASR[\%] & 共同 ASR[\%] & 平均调用 \\", r"\midrule"]
    for r in all_summary:
        task = {"sst2":"SST-2","ag_news":"AG-News","strategyQA":"StrategyQA"}[r["task"]]
        tex.append(f"{task} & V{r['variant']} & {r['eligible']} & {fmt(r['asr_pct'])} & {fmt(r['common_asr_pct'])} & {fmt(r['mean_actual_calls_common'])} " + r"\\")
    tex += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    (path / "formal_ablation_table.tex").write_text("\n".join(tex)+"\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,3,figsize=(10,3.5),constrained_layout=True)
        for ax,task in zip(axes,manifest["tasks"]):
            rs=[r for r in all_summary if r["task"]==task]
            if all(r["common_asr_pct"] is not None for r in rs):
                ax.bar(range(4),[r["common_asr_pct"] for r in rs],color=["#7f7f7f","#56b4e9","#e69f00","#009e73"])
                ax.errorbar(range(4),[r["common_asr_pct"] for r in rs],
                            yerr=[[r["common_asr_pct"]-r["common_wilson_low_pct"] for r in rs],
                                  [r["common_wilson_high_pct"]-r["common_asr_pct"] for r in rs]],fmt="none",ecolor="black",capsize=3)
            ax.set_title(task)
            ax.set_xticks(range(4)); ax.set_xticklabels(["V0","V1","V2","V3"])
            ax.set_ylim(0,105); ax.set_ylabel("ASR on common-correct inputs (%)")
        fig.savefig(path/"formal_ablation.pdf");fig.savefig(path/"formal_ablation.png",dpi=180);plt.close(fig)
    except ImportError:
        pass
    (path / "ANALYSIS_COMPLETE.json").write_text(json.dumps({"rows":len(all_summary),"paired_contrasts":len(paired_rows),"human_validation":False})+"\n")
