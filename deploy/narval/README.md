# Narval (Digital Research Alliance of Canada) runbook

This directory prepares the `pcbench` project for migration from the Windows
RTX 2050 laptop to **Narval** (NVIDIA A100, Linux, SLURM).

> **Current access status (checked 2026-12-26):** Narval is unreachable by
> design until **2027-01-05** because of the Alliance *External network shutdown*
> (2026-12-23 to 2027-01-05). CCDB is also in a holiday shutdown. The local SSH
> setup is ready (`Host computecanada`, user `kirmani`), so the first connection
> test should be done after Narval reopens.

## What is in the transfer bundle

The bundle is built outside the repository at:

```
C:\Users\MSI\Desktop\Experiments\pcbench_narval_bundle_20261226.tar.gz
```

It contains the execution snapshot under `Prompt_Compression_Energy_Study/`:

- source (`src/`), configs, scripts, tests, deploy scripts, README
- `data/processed/` (all four processed pilot datasets)
- `experiments/runs/` JSONL + summary files, including:
  - `step12_staged_fast_5samples_2repeats.jsonl` — paused at **436/640** ok rows
  - `step12_long_reduced_from_step10.jsonl` — 24 reduced LongLLMLingua rows
  - `step10_pilot_reduced_2perdataset.jsonl` + summary

It excludes the Windows `.venv` (4.96 GB), `.git`, raw downloads
(`data/raw/`), derived results, and docs figures; those are either recreated on
Narval or already on GitHub. The Git repository remains the source of truth.

## 1. Connect after Narval reopens

On Windows PowerShell:

```powershell
ssh computecanada
```

Type `1` when asked for the Duo option, then approve the push on your phone.
Keep this PowerShell session open while using VS Code Remote-SSH, or run the
remaining commands from this terminal.

## 2. Transfer and extract the bundle

From your Windows laptop:

```powershell
scp "C:\Users\MSI\Desktop\Experiments\pcbench_narval_bundle_20261226.tar.gz" computecanada:/scratch/kirmani/
```

Then on Narval:

```bash
cd /scratch/kirmani
tar -xzf pcbench_narval_bundle_20261226.tar.gz
cd Prompt_Compression_Energy_Study
```

All work should live under `/scratch/kirmani/` (20 TB, fast, **not backed up**,
deleted after 60 days of inactivity). Copy important results back to your
laptop/GitHub or `/project` when done.

## 3. Check SLURM account and cluster values

On the login node:

```bash
sacctmgr -nP show assoc user $USER format=account
sinfo -o "%P %G %D %l"
```

Use the `def-...` / `rrg-...` account for `--account` in the SLURM scripts, and
confirm the GPU partition/GRES names (`gpu:a100:1` is the default in the
templates; adjust if `sinfo` reports a different name).

## 4. Set up the Linux environment (login node, internet enabled)

The guide says Python 3.10. If `python3` is not already 3.10 on the login node,
load a Python module and pass its name so the SLURM scripts load it too:

```bash
# Example only: check `module avail python` first and use the available 3.10/3.11 module
PYTHON_MODULE=python/3.10 PYTHON_BIN=python3 bash deploy/narval/env_setup.sh
```

If `python3` is already valid, simply run:

```bash
bash deploy/narval/env_setup.sh
```

What it does:

- creates a **Linux** `.venv` in the project directory
- installs PyTorch (`torch==2.9.1` from the CUDA 12.8 wheel index by default;
  override with `TORCH_VERSION` / `TORCH_INDEX_URL` if Narval's driver needs a
  different wheel)
- installs `requirements.txt`, the pinned ML stack from
  `deploy/narval/requirements-narval.txt`, and `pcbench` itself
- downloads the three HuggingFace models needed by `configs/models.yaml` into
  `$PROJECT_DIR/.cache/huggingface` (the login node has internet; GPU nodes do
  not)
- records any loaded Python module in `.narval_env.sh` for the SLURM scripts

## 5. Smoke test on one A100 (recommended first)

The GPU nodes have no internet; the smoke script sets `HF_HUB_OFFLINE=1` and
runs only `identity`, `head_tail`, and `llmlingua2` on one sample per dataset.

```bash
# Replace def-XXXX with your allocation (or edit the script's #SBATCH line)
sbatch --account=def-XXXX deploy/narval/smoke_test.sh
squeue -u $USER
```

When it finishes, inspect the newest output:

```bash
ls -lt experiments/runs/narval_smoke_*.out
tail -80 experiments/runs/narval_smoke_*.out
cat experiments/runs/narval_smoke.jsonl.summary.json
```

Check that rows are all `status=ok`, the GPU backend is reported, and VRAM is
sensible. On A100 the CPU energy backend may still be unavailable inside the
SLURM job; GPU energy uses NVML power sampling, as configured.

## 6. Resume the paused staged run

This resumes the existing 436 rows (runner skips `status=ok` keys) and runs the
remaining 204 fast-method trials to reach 640/640:

```bash
sbatch --account=def-XXXX deploy/narval/resume_step12.sh
squeue -u $USER
```

Monitor the newest `experiments/runs/narval_step12_resume_*.out`. If the job
times out or is preempted, submit the same script again; it resumes from the
last completed row.

LongLLMLingua is intentionally **not** rerun here: its reduced 2 samples/dataset
× 1 repeat set (24 rows) is already in
`experiments/runs/step12_long_reduced_from_step10.jsonl`.

## 7. Regenerate summaries and figures

After the 640 fast rows are complete:

```bash
sbatch --account=def-XXXX deploy/narval/analyze_staged.sh
```

This combines the 640 fast rows with the 24 reduced LongLLMLingua rows (664
total), writes `experiments/results/staged_pilot/`, and refreshes
`docs/figures/`.

## 8. Bring results back to Windows

From PowerShell on the laptop (adjust paths if desired):

```powershell
scp -r computecanada:/scratch/kirmani/Prompt_Compression_Energy_Study/experiments/results/staged_pilot "C:\Users\MSI\Desktop\Experiments\Prompt_Compression_Energy_Study\experiments\results\"
scp -r computecanada:/scratch/kirmani/Prompt_Compression_Energy_Study/experiments/runs/step12_staged_fast_5samples_2repeats.jsonl* "C:\Users\MSI\Desktop\Experiments\Prompt_Compression_Energy_Study\experiments\runs\"
scp -r computecanada:/scratch/kirmani/Prompt_Compression_Energy_Study/docs/figures "C:\Users\MSI\Desktop\Experiments\Prompt_Compression_Energy_Study\docs\"
```

Then update the README/figures and commit/push from the local Git repo. Raw
JSONL and experiment results are git-ignored, so they stay local artifacts;
only code, README, and public figures are committed.

## Notes / caveats

- Do not copy the Windows `.venv` or run `activate.bat` on Narval.
- A100 compute nodes have no internet; if a model is missing from
  `$PROJECT_DIR/.cache/huggingface`, run download steps on the login node first.
- The default `torch==2.9.1` CUDA wheel is the one validated on the laptop; if
  Narval's driver rejects CUDA 12.8, set `TORCH_INDEX_URL` to a compatible
  PyTorch wheel index and rerun `env_setup.sh` (or test `torch` import/CUDA in a
  short GPU job).
- `/scratch` is not backed up and is purged after 60 days of inactivity; copy
  final results off Narval or to `/project`.
