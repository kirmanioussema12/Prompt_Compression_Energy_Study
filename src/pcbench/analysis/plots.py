"""Matplotlib figures for prompt-compression metrics by method/compression ratio.

The benchmark's main hyperparameter is the requested compression ratio
(stored as ``keep_ratio_target``: the fraction of original context tokens kept,
in {0.25, 0.50, 0.75}); ``identity`` is the uncompressed baseline shown as a
reference point at compression ratio 1.0.  For every metric we create:

* an overview figure with one panel per dataset and one line per method, and
* one figure per method with panels for each dataset plus an ALL-datasets panel.

Figures are written as PNG under ``out_dir/overview_*.png`` and
``out_dir/by_method/<metric>/<method>.png``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATASET_ORDER = ["hotpotqa", "gsm8k", "mbpp", "govreport"]
DATASET_LABELS = {
    "hotpotqa": "HotpotQA (F1)",
    "gsm8k": "GSM8K (accuracy)",
    "mbpp": "MBPP (Pass@1)",
    "govreport": "GovReport (ROUGE-L)",
    "ALL": "All datasets",
}
METHOD_ORDER = [
    "identity",
    "head_tail",
    "bm25",
    "selective_context",
    "llmlingua2",
    "llmlingua",
    "longllmlingua",
]
METHOD_LABELS = {
    "identity": "identity (baseline)",
    "head_tail": "head_tail",
    "bm25": "bm25",
    "selective_context": "selective_context",
    "llmlingua2": "llmlingua2",
    "llmlingua": "llmlingua",
    "longllmlingua": "longllmlingua",
}
METHOD_COLORS = {
    "identity": "#111111",
    "head_tail": "#1f77b4",
    "bm25": "#ff7f0e",
    "selective_context": "#2ca02c",
    "llmlingua2": "#d62728",
    "llmlingua": "#9467bd",
    "longllmlingua": "#8c564b",
}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    unit: str = ""
    reference: Optional[float] = None
    description: str = ""


METRICS: List[MetricSpec] = [
    MetricSpec(
        "quality_retention_pct",
        "Quality retention",
        "%",
        reference=100.0,
        description="compressed quality / per-sample identity quality × 100",
    ),
    MetricSpec(
        "quality_score",
        "Quality score (raw)",
        "",
        reference=None,
        description="dataset metric: HotpotQA F1, GSM8K accuracy, MBPP Pass@1, GovReport ROUGE-L",
    ),
    MetricSpec(
        "energy_saving_pct",
        "End-to-end GPU energy saving",
        "%",
        reference=0.0,
        description="(baseline total energy − compressed total energy) / baseline total energy × 100; positive is better",
    ),
    MetricSpec(
        "target_energy_saving_pct",
        "Target-model GPU energy saving (compression excluded)",
        "%",
        reference=0.0,
        description="isolates shorter-prompt savings on the target model; positive is better",
    ),
    MetricSpec(
        "latency_improvement_pct",
        "End-to-end latency improvement",
        "%",
        reference=0.0,
        description="(baseline e2e latency − compressed e2e latency) / baseline e2e latency × 100; positive is better",
    ),
    MetricSpec(
        "compression_latency_s",
        "Compression latency",
        "s",
        description="measured compressor time before target prefill",
    ),
    MetricSpec(
        "compression_energy_gpu_j",
        "Compression GPU energy",
        "J",
        description="GPU energy during compression phase only",
    ),
    MetricSpec(
        "compression_energy_share_pct",
        "Compression share of total GPU energy",
        "%",
        description="compression GPU energy / total GPU energy × 100",
    ),
    MetricSpec(
        "total_energy_gpu_j",
        "Total GPU energy (compression + target)",
        "J",
        description="end-to-end GPU energy of one trial",
    ),
    MetricSpec(
        "target_energy_gpu_j",
        "Target-model GPU energy",
        "J",
        description="prefill + decode GPU energy of the target model",
    ),
    MetricSpec(
        "e2e_latency_s",
        "End-to-end latency",
        "s",
        description="compression + prefill + decode latency",
    ),
    MetricSpec(
        "keep_ratio_actual",
        "Actual compression ratio (fraction of context kept)",
        "",
        reference=1.0,
        description="compressed context tokens / original context tokens, measured with the target tokenizer",
    ),
]


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()


def _metric_axis_label(spec: MetricSpec) -> str:
    return f"{spec.label} ({spec.unit})" if spec.unit else spec.label


def _method_order(present: Sequence[str]) -> List[str]:
    present_set = set(present)
    ordered = [m for m in METHOD_ORDER if m in present_set]
    ordered.extend(sorted(present_set - set(ordered)))
    return ordered


def _dataset_order(present: Sequence[str], include_all: bool = False) -> List[str]:
    present_set = set(present)
    ordered = [d for d in DATASET_ORDER if d in present_set]
    ordered.extend(sorted(present_set - set(ordered)))
    if include_all and "ALL" in present_set:
        ordered.append("ALL")
    return ordered


def _series(block: pd.DataFrame, method: str, dataset: str, metric_key: str):
    """Return (x, y, yerr_low, yerr_high, n) for one method in one dataset panel."""
    if block.empty:
        return None
    sub = block[(block["method"] == method) & (block["dataset"] == dataset)].copy()
    col = f"{metric_key}_median"
    if sub.empty or col not in sub.columns:
        return None
    if method == "identity":
        sub["_x"] = 1.0
        sub["_xlabel"] = "none (1.0)"
    else:
        sub["_x"] = pd.to_numeric(sub["keep_ratio_target"], errors="coerce")
    sub = sub.dropna(subset=["_x", col]).sort_values("_x")
    if sub.empty:
        return None
    y = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
    q1_col, q3_col = f"{metric_key}_q1", f"{metric_key}_q3"
    if q1_col in sub.columns and q3_col in sub.columns:
        q1 = pd.to_numeric(sub[q1_col], errors="coerce").to_numpy(dtype=float)
        q3 = pd.to_numeric(sub[q3_col], errors="coerce").to_numpy(dtype=float)
        low = np.nan_to_num(np.maximum(0.0, y - q1), nan=0.0)
        high = np.nan_to_num(np.maximum(0.0, q3 - y), nan=0.0)
    else:
        low = high = np.zeros_like(y)
    n = (
        sub["n_samples"].to_numpy(dtype=int)
        if "n_samples" in sub.columns
        else np.zeros(len(sub), dtype=int)
    )
    return sub["_x"].to_numpy(dtype=float), y, low, high, n


def _baseline_value(block: pd.DataFrame, dataset: str, spec: MetricSpec) -> Optional[float]:
    if spec.reference is not None:
        # identity/reference rows should equal the reference for relative metrics
        return float(spec.reference)
    col = f"{spec.key}_median"
    sub = block[(block["method"] == "identity") & (block["dataset"] == dataset)]
    if len(sub) and col in sub.columns:
        val = pd.to_numeric(sub[col], errors="coerce").dropna()
        if len(val):
            return float(val.iloc[0])
    return None


def _draw_baseline(ax, value: Optional[float], color: str = "#555555"):
    if value is None or not np.isfinite(value):
        return
    ax.axhline(
        value,
        color=color,
        linestyle="--",
        linewidth=1.2,
        alpha=0.85,
        zorder=1,
    )


def _style_axis(ax, spec: MetricSpec, dataset: str, show_legend: bool = False):
    ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=10)
    ax.set_xlabel("compression ratio (fraction of context kept)", fontsize=9)
    ax.set_ylabel(_metric_axis_label(spec), fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    if spec.key == "keep_ratio_actual":
        # show the requested-ratio diagonal for comparison with actual ratio
        ratios = sorted(
            {
                float(v)
                for v in np.linspace(0.25, 0.75, 3)
            }
        )
        ax.plot(ratios, ratios, color="#bbbbbb", linestyle=":", linewidth=1.0, zorder=0)
    if show_legend:
        ax.legend(fontsize=7, loc="best", frameon=True, framealpha=0.85)


def plot_metric_overview(aggregates: Dict, spec: MetricSpec, out_dir: Path) -> str:
    summary = aggregates["summary"]
    datasets = _dataset_order(summary["dataset"].dropna().unique().tolist())
    methods = _method_order(summary["method"].dropna().unique().tolist())
    if not datasets:
        raise ValueError("summary contains no datasets")
    ncols = 2
    nrows = int(np.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(12.5, 4.6 * nrows), squeeze=False, sharey=False
    )
    axes_flat = axes.ravel()
    for ax_idx, ds in enumerate(datasets):
        ax = axes_flat[ax_idx]
        _draw_baseline(ax, _baseline_value(summary, ds, spec))
        for method in methods:
            series = _series(summary, method, ds, spec.key)
            if series is None:
                continue
            x, y, low, high, n = series
            identity = method == "identity"
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([low, high]),
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method, "#333333"),
                marker="o" if not identity else "*",
                markersize=7 if identity else 5,
                linewidth=1.4,
                linestyle="none" if identity else "-",
                capsize=2,
                elinewidth=0.8,
                alpha=0.9,
            )
        _style_axis(ax, spec, ds)
        if ax_idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=7, loc="best", frameon=True, framealpha=0.85)
    for ax in axes_flat[len(datasets):]:
        ax.set_visible(False)
    n_vals = sorted(
        {
            int(v)
            for v in pd.to_numeric(summary.get("n_samples"), errors="coerce").dropna().unique()
        }
    ) if "n_samples" in summary.columns else []
    sample_note = ""
    if len(n_vals) == 1:
        sample_note = f"\nn = {n_vals[0]} samples per condition/dataset"
    elif n_vals:
        sample_note = "\nn per condition/dataset: " + ", ".join(str(v) for v in n_vals)
    fig.suptitle(
        f"{spec.label} by method vs compression ratio\n"
        f"median across samples; whiskers = IQR; identity baseline dashed at compression ratio 1.0"
        f"{sample_note}",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"overview_{_slug(spec.key)}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def plot_metric_by_method(aggregates: Dict, spec: MetricSpec, method: str, out_dir: Path) -> str:
    summary = aggregates["summary"]
    overall = aggregates.get("overall", pd.DataFrame())
    panels = []
    for ds in _dataset_order(summary["dataset"].dropna().unique().tolist()):
        panels.append((ds, summary))
    if not overall.empty:
        panels.append(("ALL", overall))
    if not panels:
        raise ValueError("no summary panels to plot")

    ncols = 3
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(15.0, 4.3 * nrows), squeeze=False, sharey=False
    )
    axes_flat = axes.ravel()
    present_methods = set(summary["method"].dropna().unique().tolist()) | set(
        overall["method"].dropna().unique().tolist() if not overall.empty else []
    )
    for ax_idx, (ds, block) in enumerate(panels):
        ax = axes_flat[ax_idx]
        _draw_baseline(ax, _baseline_value(block, ds, spec))
        series = _series(block, method, ds, spec.key)
        if series is not None:
            x, y, low, high, n = series
            identity = method == "identity"
            ax.errorbar(
                x,
                y,
                yerr=np.vstack([low, high]),
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method, "#1f77b4"),
                marker="*" if identity else "o",
                markersize=9 if identity else 5,
                linewidth=1.6,
                linestyle="none" if identity else "-",
                capsize=3,
                elinewidth=0.9,
            )
            # annotate n per point when small
            for xi, yi, ni in zip(x, y, n):
                if np.isfinite(yi) and ni:
                    ax.annotate(
                        f"n={int(ni)}",
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=6,
                        color="#333333",
                    )
        _style_axis(ax, spec, ds, show_legend=series is not None)
        if series is None:
            ax.text(
                0.5,
                0.5,
                "no finite values for this condition",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#777777",
            )
    for ax in axes_flat[len(panels):]:
        ax.set_visible(False)
    method_label = METHOD_LABELS.get(method, method)
    extra = "" if method != "identity" else " (single baseline point at compression ratio 1.0)"
    fig.suptitle(
        f"{spec.label} — method: {method_label}{extra}\n"
        f"x = requested compression ratio (fraction of context kept); dashed line = identity baseline; median ± IQR across samples",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    method_dir = out_dir / "by_method" / _slug(spec.key)
    method_dir.mkdir(parents=True, exist_ok=True)
    path = method_dir / f"{_slug(method)}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def make_all_plots(aggregates: Dict, figures_dir, *, methods: Optional[Sequence[str]] = None) -> Dict[str, List[str]]:
    """Generate all overview and per-method figures; returns paths by category."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregates["summary"]
    methods_present = _method_order(summary["method"].dropna().unique().tolist())
    if methods is not None:
        wanted = set(methods)
        methods_present = [m for m in methods_present if m in wanted]
    outputs: Dict[str, List[str]] = {"overview": [], "by_method": [], "by_metric": []}
    for spec in METRICS:
        # skip metrics not present at all in this result set
        if f"{spec.key}_median" not in summary.columns:
            continue
        overview_path = plot_metric_overview(aggregates, spec, figures_dir)
        outputs["overview"].append(overview_path)
        for method in methods_present:
            method_path = plot_metric_by_method(aggregates, spec, method, figures_dir)
            outputs["by_method"].append(method_path)
            outputs["by_metric"].append(method_path)
    return outputs
