#!/usr/bin/env bash
#SBATCH --job-name=pcbench-step12-analyze
#SBATCH --account=def-XXXX          # replace with your allocation, or pass --account on sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --export=ALL
#SBATCH --output=experiments/runs/narval_step12_analyze_%j.out
#SBATCH --error=experiments/runs/narval_step12_analyze_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PROJECT_DIR="${PROJECT_DIR:-$PWD}"
if [ -f "${PROJECT_DIR}/.narval_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${PROJECT_DIR}/.narval_env.sh"
fi
# shellcheck disable=SC1091
source "${PROJECT_DIR}/.venv/bin/activate"
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

python scripts/analyze_results.py \
  --runs \
    experiments/runs/step12_staged_fast_5samples_2repeats.jsonl \
    experiments/runs/step12_long_reduced_from_step10.jsonl \
  --out-dir experiments/results/staged_pilot \
  --public-figures-dir docs/figures \
  --experiment-id step12_staged_pilot \
  --config configs/experiment_pilot.yaml \
  --warmups 2

echo "[analyze] done: experiments/results/staged_pilot + docs/figures"
