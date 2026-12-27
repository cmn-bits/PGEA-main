#!/usr/bin/env python3
"""Freeze and execute validation -> held-out 2x2 PGEA ablations on Slurm.

All commands and parameters are saved before submission. Calibration selection
uses only the development slice, never test attack results. No expected gains
are assumed. The final collector refuses incomplete or mismatched runs.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PGEA_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))).resolve()
TASKS = ["sst2", "ag_news", "strategyQA"]
PREFIXES = ["none", "p1", "p2", "p3"]
PYTHON = sys.executable


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_metrics(data, n_classes, bins=10):
    groups = [[] for _ in range(bins)]
    correct = nulls = 0
    brier = 0.
    for row in data:
        probabilities = row["probabilities"]
        if len(probabilities) != n_classes+1 or any(not math.isfinite(v) or v < 0 for v in probabilities):
            raise ValueError("Invalid probability vector")
        if abs(sum(probabilities)-1) > 1e-5:
            raise ValueError("Probability vector does not sum to one")
        prediction = max(range(len(probabilities)), key=probabilities.__getitem__)
        if prediction != row["prediction"] or not 0 <= row["ground_truth"] < n_classes:
            raise ValueError("Prediction or ground-truth mismatch")
        confidence = probabilities[prediction]
        ok = int(prediction == row["ground_truth"])
        correct += ok
        nulls += prediction == n_classes
        groups[min(bins-1, int(confidence*bins))].append((confidence, ok))
        brier += sum((v-int(c == row["ground_truth"]))**2 for c, v in enumerate(probabilities))
    if not data:
        raise ValueError("Empty calibration set")
    ece = sum(abs(sum(c for c, _ in g)-sum(ok for _, ok in g))/len(data) for g in groups)
    return {"samples": len(data), "accuracy_pct": 100*correct/len(data),
            "null_pct": 100*nulls/len(data), "ece": ece, "brier": brier/len(data), "ece_bins": bins}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_for(manifest, output, task, prefix, transformation, calibration=False):
    command = [PYTHON, "-u", manifest["runner_snapshot"], "--model", manifest["model"],
               "--task", task, "--prefix", prefix, "--prefix-stage", "prediction",
               "--transformation", transformation, "--seed", str(manifest["search_seed"]),
               "--sample-seed", str(manifest["sample_seed"]), "--candidates", "10", "--max-positions", "5",
               "--precision", "float16", "--temperature", "0.001", "--output", str(output)]
    if calibration:
        command += ["--calibration-only", "--offset", "0", "--examples", str(manifest["validation_examples"]), "--call-budget", "2"]
    else:
        command += ["--offset", str(manifest["test_offset"]), "--examples", str(manifest["test_examples"]),
                    "--call-budget", str(manifest["actual_call_budget"])]
    return command


def run_frozen(command, output):
    if (output / "COMPLETE.json").exists():
        print(f"Already complete: {output}", flush=True)
        return
    if output.exists():
        raise RuntimeError(f"Incomplete directory exists; inspect before rerunning: {output}")
    subprocess.run(command, cwd=ROOT, check=True)


def prepare(path):
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    # Keep frozen runner directly under supplementary, preserving its ROOT logic.
    snapshot = ROOT / "supplementary" / (path.name + "_runner.py")
    if snapshot.exists():
        raise RuntimeError(f"Snapshot name collision: {snapshot}")
    shutil.copyfile(ROOT / "supplementary/run_attack.py", snapshot)
    helpers = {}
    for name in ["formal_pipeline.py", "summarize_runs.py", "formal_analysis.py"]:
        destination = path / name
        shutil.copyfile(ROOT / "supplementary" / name, destination)
        helpers[name] = digest(destination)
    manifest = {"protocol": "pgea-formal-v1", "workspace": str(path), "model": "llama3", "tasks": TASKS,
                "validation_examples": 100, "test_offset": 100, "test_examples": 200,
                "actual_call_budget": 100, "sample_seed": 20261119, "search_seed": 42,
                "runner_snapshot": str(snapshot), "runner_sha256": digest(snapshot), "helper_sha256": helpers,
                "selection": "minimum 10-bin all-input ECE among p1/p2/p3 on validation; none retained as reference",
                "scope": "single-model, three-task, one-search-seed controlled ablations; no human semantic validation",
                "registered_before_validation": True}
    sources = [ROOT / "src/prompt_prefixes.py", ROOT / "src/inference/step2_k_pred_avgpro.py", ROOT / "src/prompting/classification/base_classification_prompts.py",
               ROOT / "src/utils/shared/globals.py", ROOT / "src/utils/shared/misc.py",
               ROOT / "src/custom_constraints/sentence_encoders/universal_sentence_encoder/universal_sentence_encoder.py",
               ROOT / "src/custom_constraints/swap_constraints.py"]
    manifest["imported_source_sha256"] = {str(p): digest(p) for p in sources}
    write_json(path / "manifest.json", manifest)
    commands = []
    for task in TASKS:
        for prefix in PREFIXES:
            output = path / "validation" / f"{task}_{prefix}"
            commands.append({"phase": "validation", "task": task, "prefix": prefix,
                             "argv": command_for(manifest, output, task, prefix, "swap", True)})
    write_json(path / "validation_commands.json", commands)
    print(path)


def verify_sources(manifest):
    if digest(Path(manifest["runner_snapshot"])) != manifest["runner_sha256"]:
        raise RuntimeError("Frozen runner changed")
    for name, expected in manifest["imported_source_sha256"].items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"Imported historical source changed: {name}")
    for name, expected in manifest["helper_sha256"].items():
        if digest(Path(manifest["workspace"]) / name) != expected:
            raise RuntimeError(f"Frozen helper changed: {name}")


def validation(path, index):
    manifest = json.loads((path / "manifest.json").read_text())
    verify_sources(manifest)
    task = TASKS[index]
    for prefix in PREFIXES:
        output = path / "validation" / f"{task}_{prefix}"
        output.parent.mkdir(parents=True, exist_ok=True)
        run_frozen(command_for(manifest, output, task, prefix, "swap", True), output)


def select(path):
    manifest = json.loads((path / "manifest.json").read_text())
    verify_sources(manifest)
    selection = {}
    metrics = []
    split_ids = {}
    for task in TASKS:
        identities = None
        task_metrics = {}
        provenance = {}
        for prefix in PREFIXES:
            folder = path / "validation" / f"{task}_{prefix}"
            complete = json.loads((folder / "COMPLETE.json").read_text())
            config = json.loads((folder / "config.json").read_text())
            samples = json.loads((folder / "samples.json").read_text())
            data = read_jsonl(folder / "calibration.jsonl")
            generations = read_jsonl(folder / "generations.jsonl")
            identity = [(s["sample_id"], s["text"], s["label"]) for s in samples]
            if identities is not None and identity != identities:
                raise RuntimeError("Validation input mismatch")
            identities = identity
            if complete.get("mode") != "calibration" or complete["samples"] != len(data) or len(data) != manifest["validation_examples"]:
                raise RuntimeError("Incomplete validation set")
            if complete["calls"] != 2*len(data) or len(generations) != complete["calls"]:
                raise RuntimeError("Validation call count mismatch")
            if config["offset"] != 0 or config["smoke"] or config["prefix"] != prefix or config["runner_sha256"] != manifest["runner_sha256"]:
                raise RuntimeError("Validation protocol mismatch")
            if [r["sample_id"] for r in data] != [s["sample_id"] for s in samples]:
                raise RuntimeError("Validation identity mismatch")
            metric = calibration_metrics(data, len(config["labels"]))
            task_metrics[prefix] = metric
            metrics.append({"task": task, "prefix": prefix, **metric})
            provenance[prefix] = {name: digest(folder / name) for name in ["calibration.jsonl", "samples.json", "config.json"]}
        chosen = min(["p1", "p2", "p3"], key=lambda k: (task_metrics[k]["ece"], task_metrics[k]["null_pct"], k))
        selection[task] = {"selected_prefix": chosen, "metrics": task_metrics,
                           "beats_none_validation_ece": task_metrics[chosen]["ece"] < task_metrics["none"]["ece"],
                           "selection_uses_test_attacks": False, "source_sha256": provenance}
        split_ids[task] = [s[0] for s in identities]
    write_json(path / "selected_prefix.json", selection)
    write_json(path / "validation_ids.json", split_ids)
    with (path / "validation_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    commands = []
    for task in TASKS:
        for i, (prefix, transform) in enumerate([("none", "swap"), (selection[task]["selected_prefix"], "swap"),
                                               ("none", "combined"), (selection[task]["selected_prefix"], "combined")]):
            output = path / "test" / f"{task}_v{i}"
            commands.append({"phase": "test", "task": task, "variant": i,
                             "argv": command_for(manifest, output, task, prefix, transform)})
    write_json(path / "test_commands.json", commands)
    print(json.dumps({task: selection[task]["selected_prefix"] for task in TASKS}))


def attack(path, index):
    manifest = json.loads((path / "manifest.json").read_text())
    verify_sources(manifest)
    commands = json.loads((path / "test_commands.json").read_text())
    spec = commands[index]
    output = path / "test" / f"{spec['task']}_v{spec['variant']}"
    output.parent.mkdir(parents=True, exist_ok=True)
    run_frozen(spec["argv"], output)


def collect(path):
    manifest = json.loads((path / "manifest.json").read_text())
    selected_file = path / "selected_prefix.json"
    lines = ["# PGEA 正式补充实验状态", "", "模型：LLaMA-3；任务：SST-2、AG-News、StrategyQA。每个任务独立验证集 100 条、测试集 200 条；测试每样本最多 100 次目标模型调用。", "",
             "四组：none/swap、验证集选择前缀/swap、none/combined、验证集选择前缀/combined。未预设改进方向；一个搜索种子，不代表跨种子稳定性或人工语义验证完成。", "",
             "|任务|验证前缀完成数/4|正式条件完成数/4|", "|---|---:|---:|"]
    complete_all = selected_file.exists()
    for task in TASKS:
        val_count = sum((path / "validation" / f"{task}_{p}" / "COMPLETE.json").exists() for p in PREFIXES)
        test_count = sum((path / "test" / f"{task}_v{i}" / "COMPLETE.json").exists() for i in range(4))
        lines.append(f"|{task}|{val_count}|{test_count}|")
        complete_all = complete_all and val_count == 4 and test_count == 4
    analysis_verified = False
    failure = None
    if complete_all:
        try:
            analyzer = load_module(path / "formal_analysis.py", "frozen_formal_analysis")
            analyzer.analyze(path)
            analysis_verified = True
            lines += ["", "所有运行已完成，并完成逐样本成本、样本身份、分割互斥检查；见 FINAL_REPORT.md。"]
        except Exception as error:
            failure = str(error)
            write_json(path / "ANALYSIS_FAILED.json", {"error": failure})
            lines += ["", "运行结束，但结果核验失败，未形成可信完整结论："+failure]
    else:
        lines += ["", "仍有运行未完成或失败，没有生成完整实验结论。已完成记录保留在各运行目录。"]
    (path / "STATUS.md").write_text("\n".join(lines)+"\n")
    write_json(path / "status.json", {"all_runs_complete": bool(complete_all), "analysis_verified": analysis_verified,
                                      "all_complete": bool(complete_all and analysis_verified),
                                      "manifest_sha256": digest(path / "manifest.json")})
    print("complete:", complete_all and analysis_verified)
    if failure:
        raise RuntimeError(failure)


def submit(path):
    manifest = json.loads((path / "manifest.json").read_text())
    verify_sources(manifest)
    if (path / "jobs.json").exists():
        raise RuntimeError("Job ids already recorded; refusing duplicate submission")
    jobs = {}

    def sbatch(role, extra):
        command = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1",
                   "--nice=1000", "--job-name=pgea-"+role,
                   "--output="+str(path / "slurm-%A_%a.log"), "--chdir="+str(ROOT), *extra,
                   str(ROOT / "supplementary/formal.slurm"), role, str(path)]
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            write_json(path / "submission_failure.json", {"role": role, "error": result.stderr, "submitted_jobs": jobs})
            raise RuntimeError(result.stderr)
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Unexpected sbatch output: "+result.stdout)
        jobs[role] = job
        write_json(path / "jobs.json", jobs)
        return job

    val = sbatch("validation", ["--array=0-2%1", "--gres=gpu:1", "--cpus-per-task=4", "--mem=48G", "--time=04:00:00"])
    sel = sbatch("select", ["--dependency=afterok:"+val, "--kill-on-invalid-dep=yes", "--cpus-per-task=1", "--mem=2G", "--time=00:10:00"])
    test = sbatch("attack", ["--dependency=afterok:"+sel, "--kill-on-invalid-dep=yes", "--array=0-11%1",
                              "--gres=gpu:1", "--cpus-per-task=4", "--mem=48G", "--time=24:00:00"])
    sbatch("collect", ["--dependency=afterany:"+test, "--cpus-per-task=1", "--mem=2G", "--time=00:15:00"])
    print(json.dumps(jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "submit", "validation", "select", "attack", "collect"])
    p.add_argument("path", type=Path)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    path = args.path.resolve()
    if args.mode == "prepare":
        prepare(path)
    elif args.mode == "submit":
        submit(path)
    elif args.mode == "validation":
        if not 0 <= args.index < len(TASKS):
            p.error("validation index must be 0..2")
        validation(path, args.index)
    elif args.mode == "select":
        select(path)
    elif args.mode == "attack":
        if not 0 <= args.index < 12:
            p.error("attack index must be 0..11")
        attack(path, args.index)
    else:
        collect(path)


if __name__ == "__main__":
    main()
