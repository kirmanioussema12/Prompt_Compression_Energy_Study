"""Uncertainty and paired-test helpers for the analysis layer.

The benchmark summaries are medians over a small number of prompts per
dataset.  This module adds (a) non-parametric bootstrap confidence intervals
for medians and (b) paired Wilcoxon signed-rank tests against the identity
baseline's zero saving/improvement null.  Both operate on the sample-level
table (repeats already collapsed per sample x condition).
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

# Metrics for which a bootstrap 95% confidence interval is most informative.
BOOTSTRAP_METRICS: List[str] = [
    "total_energy_gpu_j",
    "compression_energy_gpu_j",
    "target_energy_gpu_j",
    "energy_saving_pct",
    "target_energy_saving_pct",
    "compression_energy_share_pct",
    "compression_energy_over_baseline_pct",
    "e2e_latency_s",
    "latency_improvement_pct",
    "quality_score",
    "quality_retention_pct",
    "keep_ratio_actual",
]

# Paired tests compare each derived metric against the identity baseline.
# Savings/improvement/change metrics have a null value of zero.
PAIRED_METRIC_NULLS: Dict[str, float] = {
    "energy_saving_pct": 0.0,
    "target_energy_saving_pct": 0.0,
    "latency_improvement_pct": 0.0,
    "quality_abs_change": 0.0,
    "compression_energy_share_pct": 0.0,
    "compression_energy_over_baseline_pct": 0.0,
}

_BOOTSTRAP_COLUMNS = [
    "dataset",
    "method",
    "condition",
    "keep_ratio_target",
    "metric",
    "n",
    "median",
    "mean",
    "ci_low",
    "ci_high",
    "n_boot",
    "alpha",
]

_PAIRED_COLUMNS = [
    "dataset",
    "method",
    "condition",
    "keep_ratio_target",
    "metric",
    "null_value",
    "n",
    "n_nonzero",
    "median_value",
    "median_diff",
    "statistic",
    "p_value",
    "q_value_bh",
    "significant_fdr_0.05",
]


def _sort_long(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["_is_base"] = out["method"] != "identity"
    out["_ratio_sort"] = -pd.to_numeric(out["keep_ratio_target"], errors="coerce").fillna(1.0)
    out = out.sort_values(
        ["dataset", "_is_base", "method", "_ratio_sort", "metric"],
        kind="mergesort",
    )
    return out.drop(columns=["_is_base", "_ratio_sort"]).reset_index(drop=True)


def bootstrap_median_ci_table(
    sample: pd.DataFrame,
    *,
    metrics: Optional[Sequence[str]] = None,
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
    include_datasets: bool = True,
) -> pd.DataFrame:
    """Bootstrap percentile CIs for per-group medians.

    Groups are (dataset, method, condition) when ``include_datasets`` plus
    pooled-ALL groups.  A deterministic NumPy generator is used; resampling is
    per group/metric with ``n`` equal to the number of non-missing sample rows.
    """
    if n_boot is None or int(n_boot) <= 0:
        return pd.DataFrame(columns=_BOOTSTRAP_COLUMNS)
    n_boot = int(n_boot)
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    metric_list = [m for m in (metrics or BOOTSTRAP_METRICS) if m in sample.columns]
    keys = ["method", "condition", "keep_ratio_target"]
    scopes: List[tuple] = []
    if include_datasets:
        scopes.append(("dataset", ["dataset"] + keys))
    scopes.append(("ALL", keys))

    rng = np.random.default_rng(int(seed))
    records: List[Dict] = []
    q_lo, q_hi = 100.0 * float(alpha) / 2.0, 100.0 * (1.0 - float(alpha) / 2.0)
    for scope, group_keys in scopes:
        if scope == "dataset" and not set(group_keys).issubset(sample.columns):
            continue
        grouped = sample.groupby(group_keys, dropna=False, sort=False)
        for group_key, g in grouped:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            base = dict(zip(group_keys, group_key))
            ds_label = base.get("dataset", "ALL") if scope == "dataset" else "ALL"
            for metric in metric_list:
                vals = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(dtype=float)
                n = int(len(vals))
                if n == 0:
                    continue
                if n_boot >= 1:
                    idx = rng.integers(0, n, size=(n_boot, n))
                    boot_medians = np.median(vals[idx], axis=1)
                    ci_low, ci_high = np.percentile(boot_medians, [q_lo, q_hi])
                else:  # pragma: no cover - guarded above
                    ci_low = ci_high = float(np.median(vals))
                records.append(
                    {
                        "dataset": ds_label,
                        "method": base.get("method"),
                        "condition": base.get("condition"),
                        "keep_ratio_target": base.get("keep_ratio_target"),
                        "metric": metric,
                        "n": n,
                        "median": float(np.median(vals)),
                        "mean": float(vals.mean()),
                        "ci_low": float(ci_low),
                        "ci_high": float(ci_high),
                        "n_boot": n_boot,
                        "alpha": float(alpha),
                    }
                )
    return _sort_long(pd.DataFrame(records, columns=_BOOTSTRAP_COLUMNS))


def _benjamini_hochberg(pvals: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values (NaNs preserved)."""
    p = np.asarray(list(pvals), dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    mask = np.isfinite(p)
    m = int(mask.sum())
    if m == 0:
        return q
    pv = p[mask]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=float)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    q[mask] = out
    return q


def paired_wilcoxon_table(
    sample: pd.DataFrame,
    *,
    metric_nulls: Optional[Dict[str, float]] = None,
    include_datasets: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Two-sided paired Wilcoxon signed-rank tests vs the baseline null.

    Each non-identity method/ratio is tested at the sample level against zero
    saving / zero improvement / zero quality change (``metric_nulls``).  Tests
    are run per dataset and pooled-ALL; BH q-values are computed within each
    (dataset, metric) family across method/ratio conditions.
    """
    from scipy.stats import wilcoxon

    nulls = dict(metric_nulls or PAIRED_METRIC_NULLS)
    nulls = {m: float(v) for m, v in nulls.items() if m in sample.columns}
    if not nulls:
        return pd.DataFrame(columns=_PAIRED_COLUMNS)

    keys = ["method", "condition", "keep_ratio_target"]
    scopes: List[tuple] = []
    if include_datasets:
        scopes.append(("dataset", ["dataset"] + keys))
    scopes.append(("ALL", keys))

    records: List[Dict] = []
    for scope, group_keys in scopes:
        if scope == "dataset" and not set(group_keys).issubset(sample.columns):
            continue
        grouped = sample.groupby(group_keys, dropna=False, sort=False)
        for group_key, g in grouped:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            base = dict(zip(group_keys, group_key))
            if str(base.get("method")) == "identity":
                continue
            ds_label = base.get("dataset", "ALL") if scope == "dataset" else "ALL"
            for metric, null_value in nulls.items():
                vals = (
                    pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(dtype=float)
                    - null_value
                )
                n = int(len(vals))
                if n == 0:
                    continue
                n_nonzero = int(np.count_nonzero(vals))
                if n_nonzero == 0:
                    statistic, p_value = 0.0, 1.0
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = wilcoxon(
                                vals,
                                alternative="two-sided",
                                zero_method="wilcox",
                            )
                        statistic = float(res.statistic)
                        p_value = float(res.pvalue)
                    except (ValueError, TypeError):
                        statistic, p_value = np.nan, np.nan
                records.append(
                    {
                        "dataset": ds_label,
                        "method": base.get("method"),
                        "condition": base.get("condition"),
                        "keep_ratio_target": base.get("keep_ratio_target"),
                        "metric": metric,
                        "null_value": null_value,
                        "n": n,
                        "n_nonzero": n_nonzero,
                        "median_value": float(np.median(vals + null_value)),
                        "median_diff": float(np.median(vals)),
                        "statistic": statistic,
                        "p_value": p_value,
                    }
                )

    out = pd.DataFrame(records, columns=_PAIRED_COLUMNS[:-2])
    if out.empty:
        return pd.DataFrame(columns=_PAIRED_COLUMNS)
    out["q_value_bh"] = np.nan
    for _, idx in out.groupby(["dataset", "metric"], dropna=False).groups.items():
        out.loc[idx, "q_value_bh"] = _benjamini_hochberg(out.loc[idx, "p_value"])
    out["significant_fdr_0.05"] = out["q_value_bh"].notna() & (out["q_value_bh"] < float(alpha))
    out = out[_PAIRED_COLUMNS]
    return _sort_long(out)
