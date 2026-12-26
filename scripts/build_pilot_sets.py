"""Build canonical data/processed/*_pilot30.jsonl from the raw Parquet files.

Every method in the benchmark sees exactly these prompts.  The script also
records target-tokenizer token counts for the context, the preserved query and
the complete chat-template prompt, and prints a preview for inspection.

Usage:
    python scripts/build_pilot_sets.py [--samples 30] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml
from datasets import load_dataset

from pcbench.datasets import (
    PromptSample,
    build_gsm8k_samples,
    build_govreport_samples,
    build_hotpotqa_samples,
    build_mbpp_samples,
    load_samples_jsonl,
    save_samples_jsonl,
)
from pcbench.models import build_messages


def _load_parquet(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing raw file {path}; run scripts/download_datasets.py first")
    return load_dataset("parquet", data_files=str(path), split="train")


def _summarise(values):
    values = sorted(values)
    if not values:
        return {}
    return {
        "min": values[0],
        "median": statistics.median(values),
        "max": values[-1],
        "mean": round(statistics.fmean(values), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical pilot prompt sets")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None, help="override seed from config")
    parser.add_argument(
        "--govreport-min-tokens",
        type=int,
        default=None,
        help="override GovReport min report-token filter (default from config; 1000)",
    )
    parser.add_argument(
        "--govreport-max-tokens",
        type=int,
        default=None,
        help="override GovReport max report-token filter (default from config; 3000)",
    )
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--preview", type=int, default=2)
    parser.add_argument("--stats-out", default="experiments/results/step3_dataset_stats.json")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from transformers import AutoTokenizer

    t_start = time.perf_counter()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["datasets"]
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading tokenizer {args.tokenizer} for token counts ...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    all_stats = {}
    for key, c in cfg.items():
        seed = args.seed if args.seed is not None else int(c.get("seed", 42))
        n = args.samples
        print(f"\n[build] {key} (n={n}, seed={seed})")
        t0 = time.perf_counter()
        if key == "hotpotqa":
            ds = _load_parquet(raw_dir / f"{key}__{c['split']}.parquet")
            samples = build_hotpotqa_samples(ds, n_samples=n, seed=seed)
        elif key == "gsm8k":
            test_ds = _load_parquet(raw_dir / f"{key}__{c['split']}.parquet")
            train_ds = _load_parquet(raw_dir / f"{key}__{c['exemplar_split']}.parquet")
            samples = build_gsm8k_samples(
                test_ds, train_ds, n_samples=n, n_shot=int(c.get("n_shot", 8)), seed=seed
            )
        elif key == "mbpp":
            test_ds = _load_parquet(raw_dir / f"{key}__{c['split']}.parquet")
            train_ds = _load_parquet(raw_dir / f"{key}__{c['exemplar_split']}.parquet")
            samples = build_mbpp_samples(
                test_ds, train_ds, n_samples=n, n_shot=int(c.get("n_shot", 3)), seed=seed
            )
        elif key == "govreport":
            ds = _load_parquet(raw_dir / f"{key}__{c['split']}.parquet")
            min_tokens = (
                int(args.govreport_min_tokens)
                if args.govreport_min_tokens is not None
                else int(c.get("min_tokens", 1000))
            )
            max_tokens = (
                int(args.govreport_max_tokens)
                if args.govreport_max_tokens is not None
                else int(c.get("max_tokens", 3000))
            )
            samples = build_govreport_samples(
                ds,
                count_tokens,
                n_samples=n,
                seed=seed,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            )
        else:
            raise ValueError(f"unknown dataset key {key!r}")

        # Token counts with the target tokenizer (context, preserved query, full chat prompt).
        for s in samples:
            assert s.context.strip(), f"empty context in {s.sample_id}"
            assert s.query.strip(), f"empty query in {s.sample_id}"
            assert s.gold.strip(), f"empty gold in {s.sample_id}"
            prompt = tokenizer.apply_chat_template(
                build_messages(s.context, s.query), tokenize=False, add_generation_prompt=True
            )
            s.metadata["token_counts"] = {
                "context": count_tokens(s.context),
                "query": count_tokens(s.query),
                "prompt": count_tokens(prompt),
            }

        ids = [s.sample_id for s in samples]
        assert len(ids) == len(set(ids)), f"duplicate sample ids in {key}"
        assert len(samples) == n, f"expected {n} samples for {key}, got {len(samples)}"

        out_path = out_dir / f"{key}_pilot{n}.jsonl"
        save_samples_jsonl(samples, out_path)
        # Round-trip check on the saved canonical file.
        reloaded = load_samples_jsonl(out_path)
        assert len(reloaded) == n

        tc = [s.metadata["token_counts"] for s in samples]
        stats = {
            "dataset": key,
            "n_samples": len(samples),
            "seed": seed,
            "output_path": str(out_path),
            "context_tokens": _summarise([x["context"] for x in tc]),
            "query_tokens": _summarise([x["query"] for x in tc]),
            "prompt_tokens": _summarise([x["prompt"] for x in tc]),
            "build_seconds": round(time.perf_counter() - t0, 2),
        }
        if key == "govreport":
            stats["scanned_rows"] = samples[-1].metadata["scanned_before_match"]
            stats["token_filter"] = {"min": min_tokens, "max": max_tokens}
        all_stats[key] = stats
        print(
            f"  saved {out_path} | prompt tokens median "
            f"{stats['prompt_tokens']['median']:.0f} "
            f"(range {stats['prompt_tokens']['min']}-{stats['prompt_tokens']['max']}) | "
            f"{stats['build_seconds']}s"
        )
        for s in samples[: args.preview]:
            c = s.metadata["token_counts"]
            preview_ctx = s.context[:220].replace("\n", "\\n")
            preview_gold = s.gold[:140].replace("\n", "\\n")
            print(f"  - {s.sample_id} | tokens ctx={c['context']} query={c['query']} prompt={c['prompt']}")
            print(f"      context: {preview_ctx}{'...' if len(s.context) > 220 else ''}")
            print(f"      query:   {s.query.replace(chr(10), ' | ')}")
            print(f"      gold:    {preview_gold}{'...' if len(s.gold) > 140 else ''}")

    stats_path = Path(args.stats_out)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps(
            {"samples": args.samples, "seed": args.seed, "datasets": all_stats,
             "total_seconds": round(time.perf_counter() - t_start, 2)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nstats saved: {stats_path} | total {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
