"""End-to-end analysis report: aggregate rows, hyperparameter table, plots."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .aggregate import aggregate_paths, truncation_overview, write_aggregates
from .plots import METRICS, make_all_plots
from .stats import bootstrap_median_ci_table, paired_wilcoxon_table


def _fmt_float(value) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def _present_ratios(raw: pd.DataFrame, config: Dict) -> str:
    if "keep_ratio_target" in raw.columns:
        vals = sorted(
            {
                float(v)
                for v in pd.to_numeric(raw["keep_ratio_target"], errors="coerce").dropna().unique()
            },
            reverse=True,
        )
        if vals:
            return ", ".join(_fmt_float(v) for v in vals)
    return ", ".join(_fmt_float(v) for v in config.get("keep_ratios", []))


def build_hyperparameters(
    config: Dict,
    models_config: Dict,
    methods_config: Dict,
    raw: pd.DataFrame,
    *,
    experiment_id: Optional[str] = None,
    warmups: Optional[int] = None,
    bootstrap_samples: Optional[int] = None,
    bootstrap_seed: Optional[int] = None,
) -> pd.DataFrame:
    """Return a tidy table of all benchmark hyperparameters and method settings."""
    rows: List[Dict[str, str]] = []

    def add(component: str, parameter: str, value: str, notes: str = ""):
        rows.append(
            {
                "component": str(component),
                "parameter": str(parameter),
                "value": str(value),
                "notes": str(notes),
            }
        )

    target = models_config.get("target", {}) or {}
    decoding = config.get("decoding", {}) or {}
    energy = config.get("energy", {}) or {}
    target_model = target.get("name", "Qwen/Qwen2.5-0.5B-Instruct")
    add("Target model", "model", target_model, "fp16 causal LM; fits in 4 GB RTX 2050")
    add(
        "Target model",
        "dtype / device",
        f"{target.get('dtype', 'float16')} / {target.get('device', 'cuda')}",
    )
    add(
        "Target model",
        "decoding",
        "greedy (do_sample=false, temperature=1.0, top_p=1.0)",
        "batch size 1, flash/sdpa default attention",
    )
    max_new = decoding.get("max_new_tokens", {}) or {}
    add(
        "Target model",
        "max_new_tokens by dataset",
        ", ".join(f"{k}={v}" for k, v in max_new.items()),
    )
    decode_mode = (
        raw["decode_mode"].dropna().iloc[0]
        if "decode_mode" in raw.columns and raw["decode_mode"].notna().any()
        else "cuda_graph_static_cache (or eager fallback)"
    )
    add("Target model", "decode mode", str(decode_mode), "persistent StaticCache + CUDA graph replay")
    cache_len = config.get(
        "target_max_cache_len", target.get("max_cache_len", 4096)
    )
    if "max_cache_len" in raw.columns:
        cache_vals = pd.to_numeric(raw["max_cache_len"], errors="coerce").dropna()
        if len(cache_vals):
            cache_len = int(cache_vals.iloc[0])
    add(
        "Target model",
        "static cache max length",
        str(cache_len),
        "CUDA-graph StaticCache capacity; prompts longer than capacity fall back to eager decoding",
    )
    power_limit = None
    if "power_limit" in raw.columns:
        vals = pd.to_numeric(raw["power_limit"], errors="coerce").dropna()
        if len(vals):
            power_limit = float(vals.iloc[0])
    meter_desc = (
        f"GPU: {energy.get('gpu_backend', 'power_sampler')} @ "
        f"{energy.get('power_sample_hz', 50)} Hz trapezoid integration; "
        f"power_limit={power_limit if power_limit is not None else 'enforced GPU limit (45 W)'} W; "
        "implausible samples rejected; CPU energy unavailable on Windows"
    )
    add("Energy meter", "backend", meter_desc)

    datasets = list(config.get("datasets", []))
    add("Benchmark grid", "datasets", ", ".join(datasets))
    # Derive actual sample counts from raw rows.
    sample_counts = raw.groupby("dataset")["sample_id"].nunique().to_dict()
    add(
        "Benchmark grid",
        "samples per dataset (actual)",
        ", ".join(f"{k}={v}" for k, v in sample_counts.items()),
        "unique samples present across all rows; see 'sampling by method' for staged counts",
    )
    add(
        "Benchmark grid",
        "compression ratio grid",
        _present_ratios(raw, config),
        "fraction of original context tokens kept (lower = stronger compression); query always preserved verbatim",
    )
    repeats = (
        int(pd.to_numeric(raw["repeat"], errors="coerce").dropna().max()) + 1
        if "repeat" in raw.columns and raw["repeat"].notna().any()
        else int(config.get("repeats", 1))
    )
    add("Benchmark grid", "repeats (actual max + 1)", str(repeats), "per sample × dataset × condition")
    if {"method", "dataset", "sample_id"}.issubset(raw.columns) and len(raw):
        method_order = [
            "identity",
            "head_tail",
            "bm25",
            "selective_context",
            "llmlingua2",
            "llmlingua",
            "longllmlingua",
        ]
        present = [m for m in method_order if m in set(raw["method"].dropna())]
        present += sorted(set(raw["method"].dropna()) - set(present))
        sampling_bits = []
        for method in present:
            g = raw[raw["method"] == method]
            counts = g.groupby("dataset")["sample_id"].nunique()
            if not len(counts):
                continue
            lo, hi = int(counts.min()), int(counts.max())
            sample_desc = f"{lo}" if lo == hi else f"{lo}-{hi}"
            if "repeat" in g.columns and pd.to_numeric(g["repeat"], errors="coerce").notna().any():
                rep = int(pd.to_numeric(g["repeat"], errors="coerce").dropna().max()) + 1
            else:
                rep = 1
            sampling_bits.append(f"{method}: {sample_desc} samples/dataset × {rep} repeat(s)")
        if sampling_bits:
            add(
                "Benchmark grid",
                "sampling by method (actual)",
                "; ".join(sampling_bits),
                "mixed counts indicate a staged run with expensive methods kept at a reduced sample count",
            )
    add(
        "Benchmark grid",
        "warmups",
        str(warmups if warmups is not None else config.get("warmups", 0)),
        "unmeasured target and per-compressor warm-up calls",
    )
    add(
        "Benchmark grid",
        "sample selection",
        str(config.get("sample_selection", "first") or "first"),
        "first = legacy prefix; random = seeded common subset shared by all methods",
    )
    add(
        "Benchmark grid",
        "task order",
        str(config.get("task_order", "sequential") or "sequential"),
        "randomized shuffles trials within each method block deterministically using seed",
    )
    add("Benchmark grid", "seed", str(config.get("seed", 42)))
    add(
        "Benchmark grid",
        "experiment id",
        str(experiment_id or (raw["experiment_id"].iloc[0] if "experiment_id" in raw.columns and len(raw) else config.get("name", ""))),
    )
    add("Benchmark grid", "successful trial rows analysed", str(len(raw)))
    if "hit_max_new_tokens" in raw.columns or "finish_reason" in raw.columns:
        trunc = truncation_overview(raw)
        by_ds = ", ".join(
            f"{k}={v['truncated_pct']:.1f}% ({v['n_hit_max_new_tokens']}/{v['n_trials']})"
            for k, v in trunc["by_dataset"].items()
        )
        add(
            "Benchmark grid",
            "output truncation (finish_reason=length)",
            f"overall={trunc['truncated_pct']:.1f}% ({trunc['n_hit_max_new_tokens']}/{trunc['n_trials']}); {by_ds}",
            "generation reached max_new_tokens; see truncation_diagnostics.csv for per-method/ratio detail",
        )
    if bootstrap_samples is not None and int(bootstrap_samples) > 0:
        add(
            "Analysis",
            "bootstrap median CI",
            f"{int(bootstrap_samples)} resamples, seed={bootstrap_seed if bootstrap_seed is not None else 42}",
            "non-parametric percentile 95% CI on sample-level medians in bootstrap_ci.csv",
        )
    add(
        "Analysis",
        "paired tests",
        "two-sided Wilcoxon signed-rank vs baseline zero saving/improvement/quality-change; BH FDR per dataset x metric",
        "sample-level; low n per dataset means exploratory evidence only; see paired_wilcoxon.csv",
    )
    if "status" in raw.columns:
        add(
            "Benchmark grid",
            "failed rows",
            "excluded from analysis",
            "status != 'ok' rows stay in raw JSONL but are dropped by load_results",
        )

    comp = models_config.get("compressors", {}) or {}
    sel = comp.get("selective_context", {}) or {}
    llm = comp.get("llmlingua", {}) or {}
    long = comp.get("longllmlingua", {}) or {}
    l2 = comp.get("llmlingua2", {}) or {}
    add(
        "Method: identity",
        "hyperparameters",
        "none — uncompressed baseline at compression ratio = 1.0",
        "reference for retention/savings/improvement",
    )
    add(
        "Method: head_tail",
        "hyperparameters",
        "keep first and last compression_ratio/2 of target-tokenizer context tokens",
        "rule baseline; middle dropped; query preserved; compression_ratio = fraction of context kept",
    )
    add(
        "Method: bm25",
        "hyperparameters",
        "BM25 sentence ranking (rank_bm25, query as search query) selected to target-token budget; original sentence order restored",
        "sentence counts precomputed; truncated fragment fills residual budget",
    )
    add(
        "Method: selective_context",
        "hyperparameters",
        f"scorer={sel.get('model_name', 'gpt2')}, device={sel.get('device', 'cuda')}, sentence mean self-information, chunk=512, prefix=512",
        "GPT-2 fp16; contexts >1024 positions scored in overlapping windows",
    )
    add(
        "Method: llmlingua",
        "hyperparameters",
        f"compressor={llm.get('model_name', 'Qwen/Qwen2.5-0.5B-Instruct')} fp16; rank_method=llmlingua; "
        "target_token=round(context_tokens×compression_ratio); concate_question=false; iterative_size=200 "
        "(short prompts <200 use max(16, tokens//2))",
        "small 0.5B compressor instead of paper's 7B; transformers 5 cache compatibility shim",
    )
    add(
        "Method: longllmlingua",
        "hyperparameters",
        f"compressor={long.get('model_name', 'Qwen/Qwen2.5-0.5B-Instruct')} fp16; rank_method=longllmlingua; "
        "question-aware sentence chunks; condition_in_question=after_condition; reorder_context=sort; "
        "dynamic_context_compression_ratio=0.3; condition_compare=true; context_budget=+100; "
        "iterative_size=200 (short prompts adaptive)",
        "query used for conditioning but re-appended separately by runner; small 0.5B compressor",
    )
    add(
        "Method: llmlingua2",
        "hyperparameters",
        f"classifier={l2.get('model_name', 'microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank')}; "
        "use_llmlingua2=true; token-level filter only; rate=compression_ratio; target_token=-1; "
        "max_batch_size=50; max_force_token=100",
        "BERT-base token classifier; actual target-token ratio can differ from requested rate",
    )
    present_methods = (
        raw["method"].dropna().unique().tolist() if "method" in raw.columns else []
    )
    add("Benchmark grid", "methods present in report", ", ".join(sorted(present_methods)))
    return pd.DataFrame(rows, columns=["component", "parameter", "value", "notes"])


def _df_to_markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> str:
    def esc(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(esc(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def write_hyperparameters(hyper: pd.DataFrame, out_dir: Path) -> Dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hyperparameters.csv"
    md_path = out_dir / "hyperparameters.md"
    png_path = out_dir / "hyperparameters_table.png"
    hyper.to_csv(csv_path, index=False)

    md = ["# Benchmark and method hyperparameters", ""]
    md.append(_df_to_markdown_table(hyper, ["component", "parameter", "value", "notes"]))
    md.append("")
    md_path.write_text("\n".join(md), encoding="utf-8")

    # Matplotlib table figure for the README plots section.
    table_df = hyper[["component", "parameter", "value"]].copy()
    wrapped = []
    for col in table_df.columns:
        wrapped.append(table_df[col].astype(str).map(lambda s: _wrap(s, 58)))
    display = pd.DataFrame({"component": wrapped[0], "parameter": wrapped[1], "value": wrapped[2]})
    nrows = len(display)
    row_heights = []
    for _, r in display.iterrows():
        nlines = max(str(r[c]).count("\n") + 1 for c in display.columns)
        row_heights.append(0.34 * nlines + 0.08)
    fig_height = max(4.0, sum(row_heights) + 0.8)
    fig, ax = plt.subplots(figsize=(15, fig_height))
    ax.axis("off")
    tbl = ax.table(
        cellText=display.values,
        colLabels=["component", "parameter", "value"],
        cellLoc="left",
        colLoc="left",
        colWidths=[0.14, 0.20, 0.66],
        loc="upper left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        else:
            cell.set_height(row_heights[r - 1] / fig_height)
    ax.set_title("pcbench hyperparameters and method settings", fontsize=12, pad=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"csv": str(csv_path), "md": str(md_path), "png": str(png_path)}


def _wrap(text: str, width: int) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(str(text), width=width)) or ""


def generate_report(
    run_paths,
    out_dir,
    *,
    config: Dict,
    models_config: Dict,
    methods_config: Dict,
    experiment_id: Optional[str] = None,
    warmups: Optional[int] = None,
    public_figures_dir=None,
    methods: Optional[Sequence[str]] = None,
    bootstrap_samples: int = 500,
    bootstrap_seed: int = 42,
) -> Dict:
    """Run aggregation, write CSVs/hyperparameters/figures, return manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(run_paths, (str, Path)):
        run_paths = [run_paths]
    run_paths = [Path(p) for p in run_paths]
    aggregates = aggregate_paths(run_paths)
    summary = aggregates["summary"]
    overall = aggregates["overall"]
    raw = aggregates["raw"]

    csv_paths = write_aggregates(aggregates, out_dir)
    bootstrap = bootstrap_median_ci_table(
        aggregates["sample"],
        n_boot=int(bootstrap_samples),
        seed=int(bootstrap_seed),
    )
    paired = paired_wilcoxon_table(aggregates["sample"])
    bootstrap_path = out_dir / "bootstrap_ci.csv"
    paired_path = out_dir / "paired_wilcoxon.csv"
    bootstrap.to_csv(bootstrap_path, index=False)
    paired.to_csv(paired_path, index=False)
    layer_paths = {
        "by_dataset_csv": str(out_dir / "summary_by_dataset.csv"),
        "overall_csv": str(out_dir / "summary_overall.csv"),
        "sample_level_csv": str(out_dir / "sample_level.csv"),
        "macro_csv": str(out_dir / "summary_macro.csv"),
        "truncation_csv": str(out_dir / "truncation_diagnostics.csv"),
        "samples_csv": str(out_dir / "included_samples.csv"),
        "bootstrap_ci_csv": str(bootstrap_path),
        "paired_wilcoxon_csv": str(paired_path),
    }
    hyper = build_hyperparameters(
        config,
        models_config,
        methods_config,
        raw,
        experiment_id=experiment_id,
        warmups=warmups,
        bootstrap_samples=int(bootstrap_samples),
        bootstrap_seed=int(bootstrap_seed),
    )
    hyper_paths = write_hyperparameters(hyper, out_dir)
    figures_dir = out_dir / "figures"
    fig_paths = make_all_plots(aggregates, figures_dir, methods=methods)

    public_paths: List[str] = []
    if public_figures_dir is not None:
        pub_dir = Path(public_figures_dir)
        pub_dir.mkdir(parents=True, exist_ok=True)
        # Commit-friendly public set: hyperparameter table + per-metric overview
        # figures + the per-method figure tree.
        srcs = [Path(hyper_paths["png"])] + [Path(p) for p in fig_paths["overview"]]
        for src in srcs:
            if src.exists():
                dst = pub_dir / src.name
                shutil.copy2(src, dst)
                public_paths.append(str(dst))
        # also copy the hyperparameter markdown and per-method figure tree
        shutil.copy2(hyper_paths["md"], pub_dir / "hyperparameters.md")
        public_paths.append(str(pub_dir / "hyperparameters.md"))
        by_method_src = figures_dir / "by_method"
        if by_method_src.exists():
            by_method_dst = pub_dir / "by_method"
            shutil.copytree(by_method_src, by_method_dst, dirs_exist_ok=True)
            public_paths.append(str(by_method_dst))

    samples_df = aggregates["samples"]
    count_by_dataset = {}
    if len(samples_df) and "dataset" in samples_df.columns:
        counts = samples_df.groupby("dataset")["sample_id"].nunique().sort_index()
        count_by_dataset = {str(k): int(v) for k, v in counts.items()}
    manifest = {
        "run_paths": [str(p) for p in run_paths],
        "out_dir": str(out_dir),
        "rows_ok": int(len(raw)),
        "sample_level_rows": int(len(aggregates["sample"])),
        "datasets": sorted(summary["dataset"].dropna().unique().tolist()),
        "methods": sorted(summary["method"].dropna().unique().tolist()),
        "conditions": sorted(summary["condition"].dropna().unique().tolist()),
        "metrics": [m.key for m in METRICS],
        "tables": {**csv_paths, **layer_paths, **hyper_paths},
        "figures": fig_paths,
        "figures_dir": str(figures_dir),
        "public_figures": public_paths,
        "overall_summary_rows": int(len(overall)),
        "macro_summary_rows": int(len(aggregates["macro"])),
        "truncation_diagnostics_rows": int(len(aggregates["truncation"])),
        "sample_manifest": {
            "rows": int(len(samples_df)),
            "unique_samples_by_dataset": count_by_dataset,
            "csv": str(out_dir / "included_samples.csv"),
        },
        "sample_selection": str(config.get("sample_selection", "first") or "first"),
        "task_order": str(config.get("task_order", "sequential") or "sequential"),
        "analysis_settings": {
            "bootstrap_samples": int(bootstrap_samples),
            "bootstrap_seed": int(bootstrap_seed),
            "bootstrap_confidence": 0.95,
            "macro_summary": "mean and median of per-dataset median values (equal dataset weight)",
            "paired_test": "two-sided Wilcoxon signed-rank against baseline zero saving/improvement/quality change; BH FDR within dataset x metric",
        },
        "truncation": truncation_overview(raw),
    }
    manifest_path = out_dir / "analysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
