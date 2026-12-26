"""Aggregate pcbench JSONL results, write CSV tables and matplotlib figures.

Usage:
    python scripts/analyze_results.py \
      --runs experiments/runs/step10_pilot_reduced_2perdataset.jsonl \
      --out-dir experiments/results/pilot_reduced \
      --public-figures-dir docs/figures \
      --experiment-id step10_pilot_reduced --warmups 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pcbench.analysis.report import generate_report
from pcbench.config import load_yaml


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze pcbench result JSONL files")
    parser.add_argument("--runs", nargs="+", required=True, help="one or more result JSONL files")
    parser.add_argument("--out-dir", default="experiments/results/pilot")
    parser.add_argument("--public-figures-dir", default=None)
    parser.add_argument("--config", default="configs/experiment_pilot.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--methods-config", default="configs/methods.yaml")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--warmups", type=int, default=None)
    parser.add_argument("--methods", default=None, help="comma-separated methods to plot (default all)")
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=500,
        help="bootstrap resamples for median 95%% CIs (0 disables; default 500)",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8")
    config = load_yaml(args.config)
    models_config = load_yaml(args.models_config)
    methods_config = load_yaml(args.methods_config)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    manifest = generate_report(
        args.runs,
        args.out_dir,
        config=config,
        models_config=models_config,
        methods_config=methods_config,
        experiment_id=args.experiment_id,
        warmups=args.warmups,
        public_figures_dir=args.public_figures_dir,
        methods=methods,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "figures"}, indent=2))
    figs = manifest["figures"]
    print(f"overview figures: {len(figs['overview'])}")
    print(f"by-method figures: {len(figs['by_method'])}")
    print(f"manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
