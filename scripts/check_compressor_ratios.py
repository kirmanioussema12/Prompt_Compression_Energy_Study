"""Check a compressor's actual keep ratio on processed pilot samples.

Runs compression only (no target generation) using the target model's tokenizer
so token budgets and measured ratios match the benchmark runner.  Useful before
launching a GPU pilot: verifies loading, latency, empty outputs and how close
each method gets to the requested keep ratio.

Usage:
    python scripts/check_compressor_ratios.py --methods llmlingua2 --samples 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

from pcbench.compressors import create_compressor
from pcbench.config import load_yaml
from pcbench.datasets import load_samples_jsonl


def _load_dataset(processed_dir: Path, dataset: str, n: int):
    path = processed_dir / f"{dataset}_pilot{n}.jsonl"
    if not path.exists():
        candidates = sorted(processed_dir.glob(f"{dataset}_pilot*.jsonl"))
        if not candidates:
            raise FileNotFoundError(f"no processed JSONL for {dataset} in {processed_dir}")
        path = candidates[0]
    samples = load_samples_jsonl(path)
    return samples[:n]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate compressor keep ratios")
    parser.add_argument("--methods", required=True, help="comma-separated method names")
    parser.add_argument("--datasets", default="hotpotqa,gsm8k,mbpp,govreport")
    parser.add_argument("--ratios", default="0.75,0.5,0.25")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--models-config", default="configs/models.yaml")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(encoding="utf-8")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    ratios = [float(r) for r in args.ratios.split(",") if r.strip()]
    processed_dir = Path(args.processed_dir)
    models_config = load_yaml(args.models_config)
    target_name = models_config.get("target", {}).get("name", "Qwen/Qwen2.5-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(target_name)

    report = {"samples_per_dataset": args.samples, "target_tokenizer": target_name, "results": []}
    for method in methods:
        print(f"[load] {method} ...", flush=True)
        t0 = time.perf_counter()
        comp = create_compressor(method, models_config=models_config, tokenizer=tokenizer)
        load_s = time.perf_counter() - t0
        print(f"[loaded] {method} in {load_s:.1f}s", flush=True)
        try:
            for ds in datasets:
                samples = _load_dataset(processed_dir, ds, args.samples)
                for ratio in ratios:
                    actuals = []
                    latencies = []
                    empty = 0
                    for s in samples:
                        orig = len(tokenizer.encode(s.context, add_special_tokens=False))
                        t1 = time.perf_counter()
                        out = comp.compress(s.context, s.query, ratio)
                        dt = time.perf_counter() - t1
                        act = (
                            len(tokenizer.encode(out, add_special_tokens=False))
                            if out and out.strip()
                            else 0
                        )
                        if not (out or "").strip():
                            empty += 1
                        actuals.append(act / orig if orig else 0.0)
                        latencies.append(dt)
                    errs = [abs(a - ratio) for a in actuals]
                    row = {
                        "method": method,
                        "dataset": ds,
                        "keep_ratio_target": ratio,
                        "n": len(samples),
                        "actual_mean": statistics.fmean(actuals),
                        "actual_min": min(actuals),
                        "actual_max": max(actuals),
                        "mean_abs_error": statistics.fmean(errs),
                        "max_abs_error": max(errs),
                        "empty": empty,
                        "compression_latency_mean_s": statistics.fmean(latencies),
                        "compression_latency_max_s": max(latencies),
                        "load_s": load_s,
                    }
                    report["results"].append(row)
                    print(
                        f"  {method:17s} {ds:10s} r={ratio:.2f} "
                        f"actual={row['actual_mean']:.3f} "
                        f"({row['actual_min']:.3f}-{row['actual_max']:.3f}) "
                        f"max_err={row['max_abs_error']:.3f} empty={empty} "
                        f"lat={row['compression_latency_mean_s']:.2f}s",
                        flush=True,
                    )
        finally:
            comp.close()
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
