"""pcbench command-line interface: ``python -m pcbench.cli run ...``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pcbench.compressors import create_compressor
from pcbench.config import load_yaml, seed_everything
from pcbench.datasets import load_samples_jsonl
from pcbench.runner import build_conditions, run_experiment


def _split_csv(value: str):
    return [part.strip() for part in value.split(",") if part.strip()]


def load_samples_for_dataset(processed_dir, dataset: str, n_samples: int):
    processed_dir = Path(processed_dir)
    exact = processed_dir / f"{dataset}_pilot{n_samples}.jsonl"
    if exact.exists():
        return exact, load_samples_jsonl(exact)
    candidates = sorted(processed_dir.glob(f"{dataset}_pilot*.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"no processed JSONL for {dataset!r} in {processed_dir}; "
            "run scripts/build_pilot_sets.py first"
        )
    for path in candidates:
        samples = load_samples_jsonl(path)
        if len(samples) >= n_samples:
            return path, samples[:n_samples]
    raise ValueError(
        f"not enough samples for {dataset!r}: need {n_samples}, "
        f"found files {[p.name for p in candidates]}"
    )


def cmd_run(args) -> int:
    config = load_yaml(args.config)
    models_config = load_yaml(args.models_config)
    methods_config = load_yaml(args.methods_config)
    exp_name = args.experiment_id or config.get("name", "experiment")

    if args.methods:
        config["methods"] = _split_csv(args.methods)
    if args.datasets:
        config["datasets"] = _split_csv(args.datasets)
    if args.keep_ratios:
        config["keep_ratios"] = [float(x) for x in _split_csv(args.keep_ratios)]
    if args.samples_per_dataset is not None:
        config["samples_per_dataset"] = int(args.samples_per_dataset)
    if args.repeats is not None:
        config["repeats"] = int(args.repeats)
    if args.warmups is not None:
        config["warmups"] = int(args.warmups)
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    config["name"] = exp_name
    seed_everything(seed)

    n_samples = int(config.get("samples_per_dataset", 30))
    datasets = list(config["datasets"])
    samples_by_dataset = {}
    sources = {}
    for ds in datasets:
        path, samples = load_samples_for_dataset(args.processed_dir, ds, n_samples)
        samples_by_dataset[ds] = samples
        sources[ds] = {"path": str(path), "n": len(samples)}

    conditions = build_conditions(config["methods"], config.get("keep_ratios", []))
    repeats = int(config.get("repeats", 1))
    # identity contributes 1 condition; others contribute len(ratios)
    trial_count = 0
    for ds in datasets:
        n = len(samples_by_dataset[ds])
        for cond in conditions:
            trial_count += n * repeats

    print(f"== pcbench run: {exp_name} ==")
    print(f"  config: {args.config}")
    print(f"  datasets: {json.dumps(sources)}")
    print(
        f"  methods: {config['methods']} | keep_ratios: {config.get('keep_ratios')} | "
        f"conditions: {len(conditions)} | repeats: {repeats}"
    )
    print(f"  planned trials: {trial_count} | output: {args.out}")
    if args.dry_run:
        print("  dry run only; no models loaded.")
        return 0

    out_path = Path(args.out)
    if not args.no_resume and out_path.exists():
        n_existing = sum(1 for _ in out_path.open("r", encoding="utf-8"))
        print(f"  resume enabled: {n_existing} existing line(s) in {out_path}")

    # ---- load target model ----
    from pcbench.models import HuggingFaceCausalLM
    from pcbench.models.gpu_utils import memory_summary

    tcfg = models_config.get("target", {})
    t0 = time.perf_counter()
    print(f"loading target {tcfg.get('name')} ({tcfg.get('dtype', 'float16')}, {tcfg.get('device', 'cuda')}) ...")
    target = HuggingFaceCausalLM(
        tcfg.get("name", "Qwen/Qwen2.5-0.5B-Instruct"),
        device=tcfg.get("device", "cuda"),
        dtype=tcfg.get("dtype", "float16"),
        trust_remote_code=bool(tcfg.get("trust_remote_code", False)),
    )
    mem = memory_summary(tcfg.get("device", "cuda"))
    print(
        f"  target loaded in {time.perf_counter() - t0:.1f}s | "
        f"VRAM allocated {mem['allocated_mb']:.1f} MB | reserved {mem['reserved_mb']:.1f} MB | "
        f"total {mem['total_mb']:.0f} MB | decode={target.decode_backend}"
    )

    def factory(method: str):
        print(f"  creating compressor: {method}")
        return create_compressor(
            method,
            models_config=models_config,
            methods_config=methods_config,
            tokenizer=getattr(target, "tokenizer", None),
        )

    summary = run_experiment(
        config,
        samples_by_dataset,
        out_path,
        target,
        compressor_factory=factory,
        resume=not args.no_resume,
    )
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary saved: {summary_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pcbench prompt-compression energy benchmark")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run an experiment config and write JSONL results")
    run.add_argument("--config", default="configs/experiment_pilot.yaml")
    run.add_argument("--models-config", default="configs/models.yaml")
    run.add_argument("--methods-config", default="configs/methods.yaml")
    run.add_argument("--processed-dir", default="data/processed")
    run.add_argument("--out", required=True)
    run.add_argument("--experiment-id", default=None)
    run.add_argument("--methods", default=None, help="comma-separated override")
    run.add_argument("--datasets", default=None, help="comma-separated override")
    run.add_argument("--keep-ratios", default=None, help="comma-separated override")
    run.add_argument("--samples-per-dataset", type=int, default=None)
    run.add_argument("--repeats", type=int, default=None)
    run.add_argument("--warmups", type=int, default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--no-resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
