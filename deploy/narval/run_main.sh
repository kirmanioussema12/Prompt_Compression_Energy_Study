#!/usr/bin/env bash
#SBATCH --job-name=pcbench-main
#SBATCH --account=def-XXXX          # replace with your allocation, or pass --account on sbatch
#SBATCH --partition=gpu             # verify with: sinfo -o "%P %G %D %l"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1           # verify with: sinfo -o "%P %G %D"
#SBATCH --time=12:00:00             # adjust to partition walltime; resubmit to continue
#SBATCH --export=ALL
#SBATCH --output=experiments/runs/narval_main_%j.out
#SBATCH --error=experiments/runs/narval_main_%j.err

# Full main-scale grid: pilot100 processed sets, all 7 methods, all ratios,
# 3 repeats, warmups: 2, randomized within-method trial order, seed 42,
# target StaticCache length 6144, larger generation budgets for gsm8k/govreport.
# 19 conditions x 4 datasets x 100 samples x 3 repeats = 22,800 trials.
# The JSONL is flushed after every row and resume skips status=="ok" keys, so
# if the walltime limit interrupts a method block, submit this script again.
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

OUT="${OUT:-experiments/runs/main_pilot100_full_grid.jsonl}"
mkdir -p "$(dirname "$OUT")"

echo "[main] host=$(hostname) job=${SLURM_JOB_ID:-none} project=${PROJECT_DIR} out=${OUT}"
nvidia-smi || true
python - <<'PY'
import torch
print("[main] torch", torch.__version__, "cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this job")
print("[main] device:", torch.cuda.get_device_name(0))
PY

python -m pcbench.cli run \
  --config configs/experiment_main.yaml \
  --experiment-id main_pilot100 \
  --out "$OUT"

python - "$OUT" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
ok = [r for r in rows if r.get("status") == "ok"]
errs = len(rows) - len(ok)
trunc = sum(1 for r in ok if r.get("hit_max_new_tokens") or r.get("finish_reason") == "length")
finish = Counter(str(r.get("finish_reason")) for r in ok)
by_dataset = Counter(r.get("dataset") for r in ok)
print(f"[main] total_rows={len(rows)} ok={len(ok)} errors={errs} truncated={trunc} ({100*trunc/len(ok):.1f}% of ok)" if ok else f"[main] total_rows={len(rows)} ok=0 errors={errs}")
print(f"[main] finish_reason={dict(finish)}")
print(f"[main] ok_by_dataset={dict(by_dataset)}")
expected = 19 * 4 * 100 * 3
if len(ok) < expected or errs:
    print(f"[main] INCOMPLETE: expected {expected} ok rows with 0 errors; resubmit this script to resume missing/error trials.")
    raise SystemExit(1)
print("[main] SUCCESS: full grid complete with 0 errors")
PY
