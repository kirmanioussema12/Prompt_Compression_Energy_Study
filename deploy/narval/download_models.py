#!/usr/bin/env python3
"""Download all HuggingFace models used by pcbench onto the login node.

GPU compute nodes on Narval have no internet access, so run this on a login
node (with HF_HOME pointing at scratch) before submitting GPU jobs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def collect_models(config_path: Path) -> list[str]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    names: list[str] = []

    def add(name) -> None:
        if name and str(name) not in names:
            names.append(str(name))

    target = cfg.get("target", {}) or {}
    add(target.get("name"))
    for comp in (cfg.get("compressors", {}) or {}).values():
        if isinstance(comp, dict):
            add(comp.get("model_name"))
    return names


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(repo_root / "configs" / "models.yaml"),
        help="path to models.yaml",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(f"models config not found: {config_path}")

    names = collect_models(config_path)
    if not names:
        raise SystemExit(f"no model names found in {config_path}")

    print(f"HF_HOME={__import__('os').environ.get('HF_HOME', '(default HuggingFace cache)')}")
    for name in names:
        print(f"[download] {name}", flush=True)
        path = snapshot_download(repo_id=name)
        print(f"  -> {path}", flush=True)
    print(f"[done] {len(names)} model repo(s) cached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
