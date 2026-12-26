#!/usr/bin/env bash
#SBATCH --job-name=pcbench-step12-resume
#SBATCH --account=def-XXXX          # replace with your allocation, or pass --account on sbatch
#SBATCH --partition=gpu             # verify with: sinfo -o "%P %G %D"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1           # verify with: sinfo -o "%P %G %D"
#SBATCH --time=02:00:00
#SBATCH --export=ALL
#SBATCH --output=experiments/runs/narval_step12_resume_%j.out
#SBATCH --error=experiments/runs/narval_step12_resume_%j.err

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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "[resume] host=$(hostname) job=${SLURM_JOB_ID:-none} project=${PROJECT_DIR}"
nvidia-smi || true
python - <<'PY'
import torch
print("[resume] torch", torch.__version__, "cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this job")
print("[resume] device:", torch.cuda.get_device_name(0))
PY

# No --no-resume: existing status=ok rows are skipped. The local staged run is
# now complete (640/640), so on the transferred bundle this job skips all rows
# and verifies the run on an A100; if a file is ever incomplete, it resumes the
# missing rows. The SLURM job can be resubmitted if it hits the time limit.
python -m pcbench.cli run \
  --config configs/experiment_pilot.yaml \
  --experiment-id step12_staged_fast \
  --methods identity,head_tail,bm25,selective_context,llmlingua2,llmlingua \
  --samples-per-dataset 5 --repeats 2 --warmups 2 \
  --out experiments/runs/step12_staged_fast_5samples_2repeats.jsonl

python - <<'PY'
import json
from pathlib import Path
p = Path("experiments/runs/step12_staged_fast_5samples_2repeats.jsonl")
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
ok = sum(r.get("status") == "ok" for r in rows)
print(f"[resume] total_rows={len(rows)} expected=640 ok={ok} errors={len(rows) - ok}")
if len(rows) < 640 or ok != len(rows):
    raise SystemExit("staged fast run is not complete; resubmit the SLURM job")
PY
echo "[resume] SUCCESS"
