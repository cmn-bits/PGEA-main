#!/bin/bash
# Resources and dependencies are supplied by formal_pipeline.py submit.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PGEA_PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=2
stage="$1"
experiment="$2"
python -u \
  "${experiment}/formal_pipeline.py" "${stage}" "${experiment}" \
  --index "${SLURM_ARRAY_TASK_ID:-0}"
