#!/usr/bin/env bash
#SBATCH --job-name=pcbench-main-analyze
#SBATCH --account=def-XXXX          # replace with your allocation, or pass --account on sbatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --export=ALL
#SBATCH --output=experiments/runs/narval_main_analyze_%j.out
#SBATCH --error=experiments/runs/narval_main_analyze_%j.err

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

RUN="${RUN:-experiments/runs/main_pilot100_full_grid.jsonl}"
OUT_DIR="${OUT_DIR:-experiments/results/main_pilot100}"
PUBLIC_FIGURES_DIR="${PUBLIC_FIGURES_DIR:-docs/figures}"

python scripts/analyze_results.py \
  --runs "$RUN" \
  --out-dir "$OUT_DIR" \
  --public-figures-dir "$PUBLIC_FIGURES_DIR" \
  --experiment-id main_pilot100 \
  --config configs/experiment_main.yaml \
  --warmups 2

echo "[analyze-main] done: $OUT_DIR + $PUBLIC_FIGURES_DIR"
