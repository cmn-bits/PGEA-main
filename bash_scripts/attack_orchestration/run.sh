#!/usr/bin/env bash
# Share the same defaults between a single run and the full experiment grid.
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# < 3 )); then
    echo "Usage: $0 attack|eval MODEL|all TASK|all [--dry-run] [extra Python flags]" >&2
    exit 2
fi
mode=$1
case "$mode" in
    attack) program=attack_llm.py ;;
    eval) program=robustness_eval.py ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
case "$2" in
    all) models=(llama3 mistralv03) ;;
    *) models=("$2") ;;
esac
case "$3" in
    all) tasks=(sst2 ag_news strategyQA) ;;
    sst2|ag_news|strategyQA) tasks=("$3") ;;
    *) echo "Unknown task: $3" >&2; exit 2 ;;
esac
shift 3
dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi

output="runs/$mode-$(date +%Y%m%d-%H%M%S)-$$"
for model in "${models[@]}"; do
    for task in "${tasks[@]}"; do
        k=20
        if [[ $task == strategyQA ]]; then k=6; fi
        cmd=(python "$program" --model_type "$model" --task "$task" --k_pred "$k"
             --prompting_type step2_k_pred_avg --search_method greedy_use_search
             --transformation_method pgea --n_embeddings 10 --max_iter_i 5
             --confidence_type weighted_confidence --prompt_shot_type zs
             --similarity_threshold 0.5 --similarity_technique USE --num_transformations 1
             --index_order_technique random --temperature 0.001 --num_examples 500
             --query_budget 500 --experiment_name_folder "$output" "$@")
        if [[ $dry_run == true ]]; then
            printf '%q ' "${cmd[@]}"
            printf '\n'
        else
            "${cmd[@]}"
        fi
    done
done
