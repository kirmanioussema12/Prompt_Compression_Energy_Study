#!/usr/bin/env bash
#SBATCH --job-name=pcbench-narval-smoke
#SBATCH --account=def-XXXX          # replace with your allocation, or pass --account on sbatch
#SBATCH --partition=gpu             # verify with: sinfo -o "%P %G %D"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1           # verify with: sinfo -o "%P %G %D"
#SBATCH --time=00:30:00
#SBATCH --export=ALL
#SBATCH --output=experiments/runs/narval_smoke_%j.out
#SBATCH --error=experiments/runs/narval_smoke_%j.err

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

echo "[smoke] host=$(hostname) slate=${SLURM_JOB_ID:-none} project=${PROJECT_DIR}"
nvidia-smi || true
python - <<'PY'
import torch
print("[smoke] torch", torch.__version__)
print("[smoke] cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this job")
print("[smoke] device:", torch.cuda.get_device_name(0))
PY

python -m pcbench.cli run \
  --config configs/experiment_pilot.yaml \
  --experiment-id narval_smoke \
  --methods identity,head_tail,llmlingua2 \
  --samples-per-dataset 1 --repeats 1 --warmups 1 --no-resume \
  --out experiments/runs/narval_smoke.jsonl

python - <<'PY'
import json
from pathlib import Path
p = Path("experiments/runs/narval_smoke.jsonl")
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
ok = sum(r.get("status") == "ok" for r in rows)
print(f"[smoke] rows={len(rows)} ok={ok} errors={len(rows) - ok}")
if rows:
    print("[smoke] gpu_backend:", rows[0].get("gpu_backend"))
    print("[smoke] decode_modes:", sorted({r.get("decode_mode") for r in rows}))
    print("[smoke] max peak_gpu_mem_mb:", max((r.get("peak_gpu_mem_mb") or 0) for r in rows))
if len(rows) == 0 or ok != len(rows):
    raise SystemExit("smoke test failed")
PY
echo "[smoke] SUCCESS"
