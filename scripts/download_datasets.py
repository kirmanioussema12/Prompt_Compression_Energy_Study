"""Download the 4 canonical datasets and cache each needed split as Parquet.

Raw data goes to data/raw/ (git-ignored).  The exact rows used by the pilot are
then selected deterministically by build_pilot_sets.py.

Usage:
    python scripts/download_datasets.py [--force]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml
from datasets import load_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Download canonical datasets")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["datasets"]
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for key, c in cfg.items():
        jobs.append((key, c["hf_name"], c["config"], c["split"]))
        if c.get("exemplar_split"):
            jobs.append((key, c["hf_name"], c["config"], c["exemplar_split"]))

    print("== Step 3 dataset download ==")
    for key, hf_name, config, split in jobs:
        out = raw_dir / f"{key}__{split}.parquet"
        if out.exists() and not args.force:
            print(f"[skip] {out} exists ({out.stat().st_size / 1e6:.1f} MB)")
            continue
        t0 = time.perf_counter()
        print(f"[load] {hf_name} config={config} split={split} ...")
        ds = load_dataset(hf_name, config, split=split)
        ds.to_parquet(str(out))
        print(
            f"[saved] {out} | {len(ds)} rows | {time.perf_counter() - t0:.1f}s | "
            f"cols={ds.column_names}"
        )
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
