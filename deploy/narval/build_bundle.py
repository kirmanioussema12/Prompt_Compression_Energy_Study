#!/usr/bin/env python3
"""Create the portable Narval transfer archive (with finished results, without .venv/.git/raw data)."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from datetime import date
from pathlib import Path

ROOT_FILES = [
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
]
INCLUDE_DIRS = [
    "configs",
    "deploy",
    "scripts",
    "src",
    "tests",
    "data/processed",
    "experiments/runs",
    "experiments/results",
    "docs/figures",
]
EXCLUDE_DIR_NAMES = {
    ".venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "hf_cache",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log", ".tmp"}


def _excluded(rel: Path) -> bool:
    if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
        return True
    return rel.suffix.lower() in EXCLUDE_SUFFIXES


def _normalize(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    if tarinfo.isfile():
        tarinfo.mode = 0o755 if tarinfo.name.endswith(".sh") else 0o644
    return tarinfo


def build(out_path: Path, *, root_name: str = "Prompt_Compression_Energy_Study") -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ROOT_FILES:
        p = repo_root / name
        if not p.exists():
            raise FileNotFoundError(f"required file missing: {p}")
        paths.append(p)
    for name in INCLUDE_DIRS:
        p = repo_root / name
        if not p.exists():
            raise FileNotFoundError(f"required directory missing: {p}")
        paths.append(p)

    files_added = []
    with tarfile.open(out_path, "w:gz") as tar:
        for p in paths:
            if p.is_file():
                rel = p.relative_to(repo_root)
                if not _excluded(rel):
                    tar.add(p, arcname=f"{root_name}/{rel.as_posix()}", filter=_normalize)
                    files_added.append(rel.as_posix())
            else:
                for child in sorted(p.rglob("*")):
                    if not child.is_file():
                        continue
                    rel = child.relative_to(repo_root)
                    if _excluded(rel):
                        continue
                    tar.add(
                        child,
                        arcname=f"{root_name}/{rel.as_posix()}",
                        filter=_normalize,
                    )
                    files_added.append(rel.as_posix())

    required = {
        "deploy/narval/env_setup.sh",
        "deploy/narval/smoke_test.sh",
        "deploy/narval/resume_step12.sh",
        "deploy/narval/analyze_staged.sh",
        "deploy/narval/run_main.sh",
        "deploy/narval/analyze_main.sh",
        "data/processed/hotpotqa_pilot30.jsonl",
        "data/processed/hotpotqa_pilot100.jsonl",
        "data/processed/gsm8k_pilot100.jsonl",
        "data/processed/mbpp_pilot100.jsonl",
        "data/processed/govreport_pilot100.jsonl",
        "experiments/runs/step12_staged_fast_5samples_2repeats.jsonl",
        "experiments/runs/step12_long_reduced_from_step10.jsonl",
        "experiments/results/staged_pilot/summary_overall.csv",
        "experiments/results/staged_pilot/analysis_manifest.json",
        "docs/figures/hyperparameters_table.png",
        "docs/figures/overview_energy_saving_pct.png",
    }
    missing = sorted(required - set(files_added))
    if missing:
        raise RuntimeError(f"bundle missing required files: {missing}")

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"archive: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print(f"files: {len(files_added)}")
    print(f"sha256: {digest}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_name = f"pcbench_narval_bundle_{date.today().strftime('%Y%m%d')}.tar.gz"
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[2].parent / default_name),
        help="output .tar.gz path (default: alongside the project folder)",
    )
    args = parser.parse_args()
    build(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
