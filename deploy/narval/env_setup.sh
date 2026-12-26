#!/usr/bin/env bash
# Create the Linux virtualenv and download cached models on a Narval LOGIN node.
# Usage:
#   cd /scratch/kirmani/Prompt_Compression_Energy_Study
#   bash deploy/narval/env_setup.sh
# Optional overrides:
#   PYTHON_MODULE=python/3.10 PYTHON_BIN=python3 bash deploy/narval/env_setup.sh
#   TORCH_VERSION=2.9.1 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash deploy/narval/env_setup.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$DEFAULT_PROJECT}"
cd "$PROJECT_DIR"

echo "[setup] project: $PROJECT_DIR"
ensure_module() {
  if type module >/dev/null 2>&1; then
    return 0
  fi
  local init_file
  for init_file in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /etc/profile.d/module.sh; do
    if [ -f "$init_file" ]; then
      # shellcheck disable=SC1090
      source "$init_file"
      return 0
    fi
  done
  return 1
}
if [ -n "${PYTHON_MODULE:-}" ]; then
  echo "[setup] loading module: $PYTHON_MODULE"
  if ! ensure_module; then
    echo "[error] 'module' command not available on this host"
    exit 1
  fi
  # PYTHON_MODULE may contain several names, e.g. "StdEnv/2023 python/3.10".
  # shellcheck disable=SC2086
  module load $PYTHON_MODULE
  # Persist the module load so SLURM scripts activate the same interpreter.
  {
    echo 'if ! type module >/dev/null 2>&1; then'
    echo '  for _module_init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /etc/profile.d/module.sh; do'
    echo '    if [ -f "$_module_init" ]; then source "$_module_init"; break; fi'
    echo '  done'
    echo '  unset _module_init'
    echo 'fi'
    printf 'module load %s\n' "$PYTHON_MODULE"
  } > "${PROJECT_DIR}/.narval_env.sh"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[error] '$PYTHON_BIN' not found. Load a Python module first, e.g.:"
  echo "        PYTHON_MODULE=python/3.10 bash deploy/narval/env_setup.sh"
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print("[setup] python:", sys.version.split()[0])'

if [ ! -x .venv/bin/python ]; then
  echo "[setup] creating Linux virtualenv at .venv"
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
echo "[setup] installing torch==${TORCH_VERSION} from ${TORCH_INDEX_URL}"
python -m pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"

echo "[setup] installing requirements"
python -m pip install -r requirements.txt
python -m pip install -r deploy/narval/requirements-narval.txt
python -m pip install -e . --no-deps

export HF_HOME="${HF_HOME:-${PROJECT_DIR}/.cache/huggingface}"
mkdir -p "$HF_HOME"
echo "[setup] downloading models into HF_HOME=$HF_HOME (login node internet required)"
python deploy/narval/download_models.py --config configs/models.yaml

python - <<'PY'
import torch
print("[check] torch:", torch.__version__)
print("[check] CUDA available on login node (expected False):", torch.cuda.is_available())
PY

echo "[done] environment ready. Test: sbatch --account=def-XXXX deploy/narval/smoke_test.sh"
