"""Aggregate raw pcbench JSONL runs into sample-level and condition summaries.

Pipeline:
1. keep ``status == "ok"`` rows;
2. per sample x condition, take the median across repeats (reduces noise from
   driver power smoothing / short transient phases);
3. join each sample to its own dataset's identity baseline;
4. compute quality retention, energy savings, latency improvement and
   compression overhead relative to that baseline;
5. summarise across samples per (dataset, method, keep_ratio) with median,
   mean and IQR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

RAW_NUMERIC_COLUMNS = [
    "quality_score",
    "keep_ratio_actual",
    "prompt_keep_ratio_actual",
    "context_tokens_original",
    "context_tokens_compressed",
    "prompt_tokens_original",
    "prompt_tokens_compressed",
    "output_tokens",
    "compression_latency_s",
    "compression_energy_gpu_j",
    "compression_energy_cpu_j",
    "prefill_latency_s",
    "prefill_energy_gpu_j",
    "decode_latency_s",
    "decode_energy_gpu_j",
    "target_energy_gpu_j",
    "total_energy_gpu_j",
    "total_energy_cpu_j",
    "e2e_latency_s",
    "peak_gpu_mem_mb",
]

DERIVED_COLUMNS = [
    "baseline_quality_score",
    "baseline_total_energy_gpu_j",
    "baseline_target_energy_gpu_j",
    "baseline_e2e_latency_s",
    "quality_retention_pct",
    "quality_abs_change",
    "energy_saving_pct",
    "target_energy_saving_pct",
    "latency_improvement_pct",
    "compression_energy_share_pct",
    "compression_energy_over_baseline_pct",
]

SUMMARY_COLUMNS = [
    "quality_score",
    "keep_ratio_actual",
    "prompt_keep_ratio_actual",
    "prompt_tokens_original",
    "prompt_tokens_compressed",
    "output_tokens",
    "compression_latency_s",
    "compression_energy_gpu_j",
    "prefill_latency_s",
    "prefill_energy_gpu_j",
    "decode_latency_s",
    "decode_energy_gpu_j",
    "target_energy_gpu_j",
    "total_energy_gpu_j",
    "e2e_latency_s",
    "peak_gpu_mem_mb",
    "quality_retention_pct",
    "energy_saving_pct",
    "target_energy_saving_pct",
    "latency_improvement_pct",
    "compression_energy_share_pct",
    "compression_energy_over_baseline_pct",
]


def load_results(paths) -> pd.DataFrame:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        rows = pd.read_json(path, lines=True)
        if len(rows):
            rows["source_file"] = str(path)
            frames.append(rows)
    if not frames:
        raise FileNotFoundError(f"no result rows found in {paths!r}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df.get("status", "ok") == "ok"].copy()
    for col in RAW_NUMERIC_COLUMNS + ["repeat", "max_new_tokens"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "keep_ratio_target" in df.columns:
        df["keep_ratio_target"] = pd.to_numeric(df["keep_ratio_target"], errors="coerce")
    # Output truncation flag: primary source is finish_reason == "length";
    # fall back to an explicit row field or 0 for legacy/toy rows.
    if "finish_reason" in df.columns:
        finish = df["finish_reason"].astype("string").str.strip().str.lower()
        df["hit_max_new_tokens"] = finish.eq("length").fillna(False).astype(float)
    elif "hit_max_new_tokens" in df.columns:
        df["hit_max_new_tokens"] = (
            pd.to_numeric(df["hit_max_new_tokens"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        )
    else:
        df["hit_max_new_tokens"] = 0.0
    return df


def add_condition_label(df: pd.DataFrame) -> pd.DataFrame:
    def label(row):
        ratio = row.get("keep_ratio_target")
        if pd.isna(ratio):
            return str(row["method"])
        return f"{row['method']}_{float(ratio):.2f}"

    df = df.copy()
    df["condition"] = df.apply(label, axis=1)
    return df


def _median_by_repeat(df: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    keys = ["dataset", "method", "keep_ratio_target", "condition", "sample_id"]
    for key in keys:
        if key not in df.columns:
            raise KeyError(f"result rows missing required column {key!r}")
    present = [c for c in value_cols if c in df.columns]
    grouped = df.groupby(keys, dropna=False, sort=False)
    med = grouped[present].median().reset_index()
    counts = grouped.size().reset_index(name="n_repeats")
    med = med.merge(counts, on=keys, how="left")
    # carry useful non-numeric descriptors (quality metric / task)
    for extra in ("task", "quality_metric", "model_name"):
        if extra in df.columns:
            first = grouped[extra].first().reset_index()
            med = med.merge(first, on=keys, how="left")
    return med


def build_sample_level(
    df: pd.DataFrame, *, method_col: str = "method", baseline_method: str = "identity"
) -> pd.DataFrame:
    df = add_condition_label(df)
    sample = _median_by_repeat(df, RAW_NUMERIC_COLUMNS)

    base = sample[sample[method_col] == baseline_method].copy()
    if base.empty:
        raise ValueError("no identity baseline rows found; cannot compute retention/savings")
    base_small = base[
        [
            "dataset",
            "sample_id",
            "quality_score",
            "target_energy_gpu_j",
            "total_energy_gpu_j",
            "e2e_latency_s",
        ]
    ].rename(
        columns={
            "quality_score": "baseline_quality_score",
            "target_energy_gpu_j": "baseline_target_energy_gpu_j",
            "total_energy_gpu_j": "baseline_total_energy_gpu_j",
            "e2e_latency_s": "baseline_e2e_latency_s",
        }
    )
    s = sample.merge(base_small, on=["dataset", "sample_id"], how="left")

    bq = s["baseline_quality_score"]
    be = s["baseline_total_energy_gpu_j"]
    bt = s["baseline_target_energy_gpu_j"]
    bl = s["baseline_e2e_latency_s"]
    s["quality_abs_change"] = s["quality_score"] - bq
    s["quality_retention_pct"] = np.where(bq > 0, s["quality_score"] / bq * 100.0, np.nan)
    s["energy_saving_pct"] = np.where(
        be > 0, (be - s["total_energy_gpu_j"]) / be * 100.0, np.nan
    )
    s["target_energy_saving_pct"] = np.where(
        bt > 0, (bt - s["target_energy_gpu_j"]) / bt * 100.0, np.nan
    )
    s["latency_improvement_pct"] = np.where(
        bl > 0, (bl - s["e2e_latency_s"]) / bl * 100.0, np.nan
    )
    total_e = s["total_energy_gpu_j"]
    s["compression_energy_share_pct"] = np.where(
        total_e > 0, s["compression_energy_gpu_j"] / total_e * 100.0, np.nan
    )
    s["compression_energy_over_baseline_pct"] = np.where(
        be > 0, s["compression_energy_gpu_j"] / be * 100.0, np.nan
    )
    return s


def _agg_block(g: pd.DataFrame, value_cols: Iterable[str]) -> pd.Series:
    out = {}
    for col in value_cols:
        if col not in g.columns:
            continue
        vals = pd.to_numeric(g[col], errors="coerce").dropna()
        if len(vals) == 0:
            # Keep a consistent key set across groups even when a metric is
            # all-NaN in one condition (otherwise DataFrame.apply returns a
            # ragged long table instead of one wide row per condition).
            out[f"{col}_median"] = np.nan
            out[f"{col}_mean"] = np.nan
            out[f"{col}_q1"] = np.nan
            out[f"{col}_q3"] = np.nan
            out[f"{col}_n"] = 0
            continue
        out[f"{col}_median"] = vals.median()
        out[f"{col}_mean"] = vals.mean()
        out[f"{col}_q1"] = vals.quantile(0.25)
        out[f"{col}_q3"] = vals.quantile(0.75)
        out[f"{col}_n"] = int(len(vals))
    out["n_samples"] = int(g["sample_id"].nunique())
    return pd.Series(out)


def summarize_sample_level(sample: pd.DataFrame, *, include_datasets: bool = True) -> pd.DataFrame:
    cols = [c for c in SUMMARY_COLUMNS if c in sample.columns]
    keys = ["method", "condition", "keep_ratio_target"]
    if include_datasets:
        keys = ["dataset"] + keys
    # keep consistent ordering: identity first, then by method/ratio
    grouped = sample.groupby(keys, dropna=False, sort=False)
    records = []
    for group_key, g in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(keys, group_key))
        row.update(_agg_block(g, cols).to_dict())
        records.append(row)
    summary = pd.DataFrame(records)
    # dataset_id for overall summary
    if not include_datasets:
        summary.insert(0, "dataset", "ALL")
    # sort: identity first then alphabetic method and ratio descending
    summary["_is_base"] = summary["method"] != "identity"
    summary["_ratio_sort"] = -summary["keep_ratio_target"].fillna(1.0)
    sort_cols = ["dataset", "_is_base", "method", "_ratio_sort"]
    summary = summary.sort_values(sort_cols, kind="mergesort").drop(
        columns=["_is_base", "_ratio_sort"]
    )
    return summary.reset_index(drop=True)


def _sort_condition_frame(df: pd.DataFrame, extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_is_base"] = out["method"] != "identity"
    out["_ratio_sort"] = -pd.to_numeric(out["keep_ratio_target"], errors="coerce").fillna(1.0)
    sort_cols = ["dataset", "_is_base", "method", "_ratio_sort", *extra_cols]
    out = out.sort_values(sort_cols, kind="mergesort")
    return out.drop(columns=["_is_base", "_ratio_sort"]).reset_index(drop=True)


def summarize_macro(
    summary_by_dataset: pd.DataFrame, *, metrics: Iterable[str] = SUMMARY_COLUMNS
) -> pd.DataFrame:
    """Dataset-balanced macro summary of the per-dataset medians.

    Each dataset contributes equally regardless of its prompt count.  For each
    method/condition and metric we report the mean and median of the per-dataset
    median values, plus the min/max dataset median.  This complements the
    pooled-sample ``summary_overall.csv`` table, which weights datasets by
    their number of samples.
    """
    columns = [
        "dataset",
        "method",
        "condition",
        "keep_ratio_target",
        "metric",
        "n_datasets",
        "macro_mean_of_dataset_medians",
        "macro_median_of_dataset_medians",
        "min_dataset_median",
        "max_dataset_median",
    ]
    if summary_by_dataset.empty:
        return pd.DataFrame(columns=columns)
    metric_list = [m for m in metrics if f"{m}_median" in summary_by_dataset.columns]
    records: List[dict] = []
    keys = ["method", "condition", "keep_ratio_target"]
    for group_key, g in summary_by_dataset.groupby(keys, dropna=False, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(keys, group_key))
        for metric in metric_list:
            vals = pd.to_numeric(g[f"{metric}_median"], errors="coerce").dropna()
            if len(vals) == 0:
                continue
            records.append(
                {
                    **base,
                    "dataset": "MACRO",
                    "metric": metric,
                    "n_datasets": int(len(vals)),
                    "macro_mean_of_dataset_medians": float(vals.mean()),
                    "macro_median_of_dataset_medians": float(vals.median()),
                    "min_dataset_median": float(vals.min()),
                    "max_dataset_median": float(vals.max()),
                }
            )
    out = pd.DataFrame(records, columns=columns)
    return _sort_condition_frame(out, extra_cols=("metric",))


def build_truncation_diagnostics(raw: pd.DataFrame) -> pd.DataFrame:
    """Per dataset/method/ratio output-token and max_new_tokens truncation stats."""
    columns = [
        "dataset",
        "method",
        "condition",
        "keep_ratio_target",
        "n_trials",
        "n_hit_max_new_tokens",
        "truncated_pct",
        "output_tokens_median",
        "output_tokens_mean",
        "output_tokens_min",
        "output_tokens_max",
        "max_new_tokens_median",
        "finish_reason_counts",
    ]
    if raw.empty or "dataset" not in raw.columns or "method" not in raw.columns:
        return pd.DataFrame(columns=columns)
    df = add_condition_label(raw)
    df["_hit"] = (
        pd.to_numeric(df["hit_max_new_tokens"], errors="coerce").fillna(0.0)
        if "hit_max_new_tokens" in df.columns
        else 0.0
    )
    records: List[dict] = []
    keys = ["dataset", "method", "condition", "keep_ratio_target"]
    for group_key, g in df.groupby(keys, dropna=False, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(keys, group_key))
        n = int(len(g))
        hits = int((g["_hit"] > 0).sum())
        out_tokens = (
            pd.to_numeric(g["output_tokens"], errors="coerce").dropna()
            if "output_tokens" in g.columns
            else pd.Series(dtype=float)
        )
        max_new = (
            pd.to_numeric(g["max_new_tokens"], errors="coerce").dropna()
            if "max_new_tokens" in g.columns
            else pd.Series(dtype=float)
        )
        reasons = ""
        if "finish_reason" in g.columns:
            counts = g["finish_reason"].fillna("missing").astype(str).value_counts().sort_index()
            reasons = "; ".join(f"{k}={int(v)}" for k, v in counts.items())
        records.append(
            {
                **base,
                "n_trials": n,
                "n_hit_max_new_tokens": hits,
                "truncated_pct": (100.0 * hits / n) if n else np.nan,
                "output_tokens_median": float(out_tokens.median()) if len(out_tokens) else np.nan,
                "output_tokens_mean": float(out_tokens.mean()) if len(out_tokens) else np.nan,
                "output_tokens_min": float(out_tokens.min()) if len(out_tokens) else np.nan,
                "output_tokens_max": float(out_tokens.max()) if len(out_tokens) else np.nan,
                "max_new_tokens_median": float(max_new.median()) if len(max_new) else np.nan,
                "finish_reason_counts": reasons,
            }
        )
    out = pd.DataFrame(records, columns=columns)
    return _sort_condition_frame(out)


def build_sample_manifest(raw: pd.DataFrame) -> pd.DataFrame:
    """Document the exact sample IDs, methods, conditions and trials present."""
    columns = [
        "dataset",
        "sample_id",
        "n_methods",
        "methods",
        "n_conditions",
        "conditions",
        "n_trials",
        "repeat_min",
        "repeat_max",
    ]
    if raw.empty or "dataset" not in raw.columns or "sample_id" not in raw.columns:
        return pd.DataFrame(columns=columns)
    df = add_condition_label(raw)
    records: List[dict] = []
    for (ds, sid), g in df.groupby(["dataset", "sample_id"], dropna=False, sort=False):
        methods = sorted(g["method"].dropna().astype(str).unique().tolist())
        conditions = sorted(g["condition"].dropna().astype(str).unique().tolist())
        repeats = pd.to_numeric(g.get("repeat", pd.Series(dtype=float)), errors="coerce").dropna()
        records.append(
            {
                "dataset": str(ds),
                "sample_id": str(sid),
                "n_methods": len(methods),
                "methods": "; ".join(methods),
                "n_conditions": len(conditions),
                "conditions": "; ".join(conditions),
                "n_trials": int(len(g)),
                "repeat_min": int(repeats.min()) if len(repeats) else np.nan,
                "repeat_max": int(repeats.max()) if len(repeats) else np.nan,
            }
        )
    out = pd.DataFrame(records, columns=columns)
    if out.empty:
        return out
    return out.sort_values(["dataset", "sample_id"], kind="mergesort").reset_index(drop=True)


def truncation_overview(raw: pd.DataFrame) -> dict:
    """Compact JSON-serialisable truncation summary for the manifest/table."""
    if raw is None or raw.empty:
        return {
            "n_trials": 0,
            "n_hit_max_new_tokens": 0,
            "truncated_pct": 0.0,
            "by_dataset": {},
            "by_method": {},
            "finish_reason_counts": {},
        }
    hit = (
        pd.to_numeric(raw["hit_max_new_tokens"], errors="coerce").fillna(0.0)
        if "hit_max_new_tokens" in raw.columns
        else pd.Series(0.0, index=raw.index)
    )
    n = int(len(raw))
    hits = int((hit > 0).sum())

    def _scope(frame_hits: pd.Series) -> dict:
        total = int(len(frame_hits))
        n_hit = int((frame_hits > 0).sum())
        return {
            "n_trials": total,
            "n_hit_max_new_tokens": n_hit,
            "truncated_pct": round(100.0 * n_hit / total, 4) if total else 0.0,
        }

    by_dataset = {
        str(ds): _scope(hit.loc[idx])
        for ds, idx in raw.groupby("dataset", sort=True).groups.items()
    }
    by_method = {
        str(method): _scope(hit.loc[idx])
        for method, idx in raw.groupby("method", sort=True).groups.items()
    }
    finish_counts = {}
    if "finish_reason" in raw.columns:
        counts = raw["finish_reason"].fillna("missing").astype(str).value_counts().sort_index()
        finish_counts = {str(k): int(v) for k, v in counts.items()}
    return {
        "n_trials": n,
        "n_hit_max_new_tokens": hits,
        "truncated_pct": round(100.0 * hits / n, 4) if n else 0.0,
        "by_dataset": by_dataset,
        "by_method": by_method,
        "finish_reason_counts": finish_counts,
    }


def aggregate_paths(paths) -> dict:
    df = load_results(paths)
    sample = build_sample_level(df)
    by_dataset = summarize_sample_level(sample, include_datasets=True)
    overall = summarize_sample_level(sample, include_datasets=False)
    macro = summarize_macro(by_dataset)
    truncation = build_truncation_diagnostics(df)
    samples = build_sample_manifest(df)
    return {
        "raw": df,
        "sample": sample,
        "summary": by_dataset,
        "overall": overall,
        "macro": macro,
        "truncation": truncation,
        "samples": samples,
    }


def write_aggregates(result: dict, out_dir) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "sample_csv": out_dir / "sample_level.csv",
        "summary_csv": out_dir / "summary_by_dataset.csv",
        "overall_csv": out_dir / "summary_overall.csv",
        "macro_csv": out_dir / "summary_macro.csv",
        "truncation_csv": out_dir / "truncation_diagnostics.csv",
        "samples_csv": out_dir / "included_samples.csv",
    }
    result["sample"].to_csv(paths["sample_csv"], index=False)
    result["summary"].to_csv(paths["summary_csv"], index=False)
    result["overall"].to_csv(paths["overall_csv"], index=False)
    result["macro"].to_csv(paths["macro_csv"], index=False)
    result["truncation"].to_csv(paths["truncation_csv"], index=False)
    result["samples"].to_csv(paths["samples_csv"], index=False)
    return {k: str(v) for k, v in paths.items()}
