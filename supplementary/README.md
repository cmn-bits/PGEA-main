# Reproducing the supplementary experiments

Follow the [installation instructions](../README.md#installation) first. Run all commands from the repository root in Bash. Use a fresh output directory for each experiment. The runners store prompts, model responses and local paths under `runs/`, which Git ignores.

## Quick checks without a GPU

The first command validates the arguments using only the Python standard library. The tests use synthetic inputs to check metrics, prompt templates and call counts.

```bash
python supplementary/run_attack.py --task sst2 --output runs/demo --dry-run
python -m pip install -r supplementary/requirements-test.txt
python -m unittest discover -s supplementary -p 'test_*.py' -v
```

## One attack with a generation budget

This smoke test uses four SST-2 inputs and at most ten target-model generations per input. Remove `--smoke` for research runs and specify the desired sample size and budget.

```bash
python supplementary/run_attack.py --model llama3 --task sst2 \
    --prefix none --transformation combined --examples 4 --call-budget 10 \
    --smoke --output runs/smoke
python supplementary/summarize_runs.py runs/smoke --output runs/smoke-audit
```

Each completed run has a `COMPLETE.json` marker. The summary checks per-input calls and token counts against `generations.jsonl`. The call budget covers the initial two-stage prediction and subsequent target-model generations. Cache hits, BERT proposals and USE embeddings do not count toward it. The main TextAttack scripts count candidate evaluations in `num_queries`, so the two counters measure different operations.

Use `--offset` and `--examples` to choose a fixed slice after shuffling. The default angular similarity threshold is `1 - 0.5 / π`, equivalent to `--similarity_threshold 0.5` in the main attack script. Automatic similarity checks cannot establish human judgments of semantic equivalence.

## Prefix and transformation ablation

This protocol uses Llama 3 and a generic classification template. For each task, shuffle with seed 20261119 and select the prefix with the lowest 10-bin top-label ECE among `p1`, `p2` and `p3` on the first 100 examples. Keep the no-prefix condition as a separate control. The next 200 examples form the test set. Cross the two prefix conditions with `swap` and `combined` using search seed 42 and a 100-call limit per example.

```bash
set -e
run=runs/ablation
python supplementary/formal_pipeline.py prepare "$run"
for i in {0..2}; do
    python supplementary/formal_pipeline.py validation "$run" --index "$i"
done
python supplementary/formal_pipeline.py select "$run"
for i in {0..11}; do
    python supplementary/formal_pipeline.py attack "$run" --index "$i"
done
python supplementary/formal_pipeline.py collect "$run"
```

On Slurm, you can run `python supplementary/formal_pipeline.py submit "$run"` immediately after `prepare` to schedule all remaining stages. Use either Slurm or the manual loops. Each run needs a distinct directory basename because `prepare` freezes the runner under `supplementary/`.

Check `STATUS.md` before reading `formal_summary.csv` and `paired_contrasts.csv`. Attack success rate divides successes by successes plus failures. Skipped examples are reported separately. The paired comparison uses examples correctly classified under all four conditions. Budget checkpoints describe observed trajectories. To measure independent budgets, rerun the search for each limit.

## Confidence prompt styles

This calibration experiment uses the original task templates. Llama 3 and Mistral each process 100 inputs per task. Four confidence prompts share the initial label guesses for each input. The primary metric is the macro average of classwise ECE over the real classes. This differs from the top-label ECE used for prefix selection above.

```bash
set -e
run=runs/styles
python supplementary/prefix_style_experiment.py prepare "$run"
for i in {0..5}; do
    python "$run/runner.py" run "$run" --index "$i"
done
python "$run/runner.py" collect "$run"
```

Check `template_audit.json` for prompt parity and `TABLE_COMPLETE.json` for completion. The collector writes `metrics_long.csv` and `table.csv`. A single seed only supports estimates of variation across sampled inputs.

## Analyze a TextAttack CSV

Replace the example path with a `normal_*.csv` file produced by `attack_llm.py`. The analyzer reports label validity, success rates, Wilson intervals and support quartiles when scores are available.

```bash
python supplementary/analyze_history.py path/to/normal_run.csv \
    --model llama3 --task sst2 --output runs/legacy-audit
```
