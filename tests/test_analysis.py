"""Unit tests for aggregation, plotting, and hyperparameter report helpers."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pcbench.analysis.aggregate import (
    aggregate_paths,
    build_sample_level,
    build_truncation_diagnostics,
    load_results,
    summarize_macro,
    write_aggregates,
)
from pcbench.analysis.plots import METRICS, plot_metric_by_method, plot_metric_overview
from pcbench.analysis.report import build_hyperparameters, generate_report, write_hyperparameters
from pcbench.analysis.stats import (
    bootstrap_median_ci_table,
    paired_wilcoxon_table,
)


def _row(
    *,
    dataset="hotpotqa",
    sample_id="s1",
    method="identity",
    ratio=None,
    repeat=0,
    quality=1.0,
    comp_latency=0.0,
    comp_energy=0.0,
    target_energy=10.0,
    e2e=2.0,
    actual_ratio=1.0,
    finish_reason="eos",
    max_new_tokens=256,
):
    return {
        "experiment_id": "toy",
        "dataset": dataset,
        "sample_id": sample_id,
        "task": "qa",
        "quality_metric": "f1",
        "method": method,
        "keep_ratio_target": ratio,
        "repeat": repeat,
        "quality_score": quality,
        "keep_ratio_actual": actual_ratio,
        "context_tokens_original": 100,
        "context_tokens_compressed": 100 * actual_ratio,
        "prompt_tokens_original": 110,
        "prompt_tokens_compressed": 100 * actual_ratio + 10,
        "output_tokens": 5,
        "finish_reason": finish_reason,
        "max_new_tokens": max_new_tokens,
        "compression_latency_s": comp_latency,
        "compression_energy_gpu_j": comp_energy,
        "prefill_latency_s": 0.5,
        "prefill_energy_gpu_j": target_energy / 2,
        "decode_latency_s": 0.5,
        "decode_energy_gpu_j": target_energy / 2,
        "target_energy_gpu_j": target_energy,
        "total_energy_gpu_j": comp_energy + target_energy,
        "e2e_latency_s": e2e,
        "peak_gpu_mem_mb": 1200.0,
        "status": "ok",
        "error": "",
    }


def test_build_sample_level_medians_repeats_and_derived_metrics(tmp_path):
    rows = [
        # baseline: median target energy = 11, median e2e = 5, quality = 1.0
        _row(repeat=0, target_energy=10.0, e2e=4.0),
        _row(repeat=1, target_energy=12.0, e2e=6.0),
        # head_tail 0.5: median comp energy 1.0, target 6.2 => total 7.2, e2e 2.5
        _row(method="head_tail", ratio=0.5, repeat=0, quality=0.8, comp_latency=1.0,
             comp_energy=1.0, target_energy=6.0, e2e=2.0, actual_ratio=0.5),
        _row(method="head_tail", ratio=0.5, repeat=1, quality=0.8, comp_latency=1.2,
             comp_energy=1.0, target_energy=6.4, e2e=3.0, actual_ratio=0.5),
        # error rows must be dropped
        {**_row(method="head_tail", ratio=0.5, repeat=2), "status": "error", "error": "boom"},
    ]
    path = tmp_path / "rows.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    df = load_results(path)
    assert len(df) == 4  # error row dropped
    sample = build_sample_level(df)
    row = sample[(sample.method == "head_tail") & (sample.keep_ratio_target == 0.5)].iloc[0]
    assert row["n_repeats"] == 2
    assert row["target_energy_gpu_j"] == pytest.approx(6.2)
    assert row["total_energy_gpu_j"] == pytest.approx(7.2)
    assert row["e2e_latency_s"] == pytest.approx(2.5)
    assert row["quality_score"] == pytest.approx(0.8)
    assert row["baseline_quality_score"] == pytest.approx(1.0)
    assert row["quality_retention_pct"] == pytest.approx(80.0)
    assert row["energy_saving_pct"] == pytest.approx((11.0 - 7.2) / 11.0 * 100.0)
    assert row["target_energy_saving_pct"] == pytest.approx((11.0 - 6.2) / 11.0 * 100.0)
    assert row["latency_improvement_pct"] == pytest.approx((5.0 - 2.5) / 5.0 * 100.0)
    assert row["compression_energy_share_pct"] == pytest.approx(1.0 / 7.2 * 100.0)
    assert row["compression_energy_over_baseline_pct"] == pytest.approx(1.0 / 11.0 * 100.0)


def test_aggregate_paths_and_summary(tmp_path):
    rows = []
    for sid, base_q, base_e in [("s1", 1.0, 10.0), ("s2", 0.5, 20.0)]:
        rows.append(_row(sample_id=sid, quality=base_q, target_energy=base_e, e2e=2.0))
        rows.append(
            _row(
                sample_id=sid,
                method="bm25",
                ratio=0.5,
                quality=base_q * 0.5,
                comp_latency=0.2,
                comp_energy=0.5,
                target_energy=base_e * 0.6,
                e2e=1.5,
                actual_ratio=0.55,
            )
        )
    path = tmp_path / "run.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    agg = aggregate_paths(path)
    assert len(agg["raw"]) == 4
    summary = agg["summary"]
    assert {"dataset", "method", "condition", "keep_ratio_target", "n_samples"}.issubset(summary.columns)
    bm = summary[(summary.method == "bm25") & (summary.dataset == "hotpotqa")].iloc[0]
    assert bm["n_samples"] == 2
    assert bm["energy_saving_pct_median"] == pytest.approx(36.25)
    assert bm["quality_retention_pct_median"] == pytest.approx(50.0)
    overall = agg["overall"]
    assert overall.iloc[0]["dataset"] == "ALL"
    paths = write_aggregates(agg, tmp_path / "out")
    assert all(pd.read_csv(p).shape[0] > 0 for p in paths.values())


def test_summary_stays_wide_when_metric_is_all_nan_in_some_conditions(tmp_path):
    rows = [
        _row(dataset="hotpotqa", sample_id="h1", quality=0.0),
        _row(dataset="hotpotqa", sample_id="h1", method="bm25", ratio=0.5, quality=0.5, target_energy=6.0, comp_energy=0.5),
        _row(dataset="mbpp", sample_id="m1", quality=1.0),
        _row(dataset="mbpp", sample_id="m1", method="bm25", ratio=0.5, quality=0.5, target_energy=6.0, comp_energy=0.5),
    ]
    path = tmp_path / "ragged.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    agg = aggregate_paths(path)
    summary = agg["summary"]
    expected = {'dataset', 'method', 'condition', 'keep_ratio_target', 'n_samples', 'quality_retention_pct_median', 'energy_saving_pct_median'}
    assert expected.issubset(summary.columns)
    assert len(summary) == 4
    assert set(summary["dataset"]) == {"hotpotqa", "mbpp"}
    assert all(summary["n_samples"] == 1)


def test_plots_generate_pngs(tmp_path):
    # two datasets, three conditions -> compact synthetic aggregate
    rows = []
    for ds, base_e in [("hotpotqa", 10.0), ("mbpp", 20.0)]:
        rows.append(_row(dataset=ds, sample_id=f"{ds}_1", method="identity", target_energy=base_e, e2e=2.0, quality=1.0))
        for ratio in (0.5, 0.25):
            rows.append(
                _row(
                    dataset=ds, sample_id=f"{ds}_1", method="bm25", ratio=ratio,
                    quality=1.0, comp_latency=0.1, comp_energy=0.5,
                    target_energy=base_e * ratio, e2e=1.0, actual_ratio=ratio,
                )
            )
    path = tmp_path / "run.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    agg = aggregate_paths(path)
    spec = [m for m in METRICS if m.key == "energy_saving_pct"][0]
    overview = plot_metric_overview(agg, spec, tmp_path / "figs")
    by_method = plot_metric_by_method(agg, spec, "bm25", tmp_path / "figs")
    assert (tmp_path / "figs" / "overview_energy_saving_pct.png").exists()
    assert (tmp_path / "figs" / "by_method" / "energy_saving_pct" / "bm25.png").exists()
    assert overview.endswith(".png") and by_method.endswith(".png")


def test_hyperparameters_and_report(tmp_path):
    config = {
        "seed": 42,
        "datasets": ["hotpotqa", "mbpp"],
        "keep_ratios": [0.75, 0.5, 0.25],
        "repeats": 1,
        "warmups": 1,
        "decoding": {"do_sample": False, "max_new_tokens": {"hotpotqa": 256, "mbpp": 512}},
        "energy": {"gpu_backend": "power_sampler", "power_sample_hz": 50},
    }
    models_config = {
        "target": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "dtype": "float16", "device": "cuda"},
        "compressors": {
            "selective_context": {"model_name": "gpt2", "device": "cuda"},
            "llmlingua": {"model_name": "Qwen/Qwen2.5-0.5B-Instruct", "device": "cuda"},
            "longllmlingua": {"model_name": "Qwen/Qwen2.5-0.5B-Instruct", "device": "cuda"},
            "llmlingua2": {"model_name": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank", "device": "cuda"},
        },
    }
    raw = pd.DataFrame(
        [
            _row(dataset="hotpotqa", sample_id="s1", method="identity", target_energy=10.0, e2e=2.0),
            _row(dataset="hotpotqa", sample_id="s1", method="bm25", ratio=0.5, target_energy=6.0, comp_latency=0.1, comp_energy=0.5, e2e=1.2, actual_ratio=0.5),
        ]
    )
    hyper = build_hyperparameters(config, models_config, {}, raw, experiment_id="toy", warmups=1)
    text = "\n".join(hyper["component"] + " " + hyper["parameter"] + " " + hyper["value"])
    assert "Qwen/Qwen2.5-0.5B-Instruct" in text
    grid = hyper[hyper["parameter"] == "compression ratio grid"]["value"].iloc[0]
    assert "0.5" in grid
    sampling = hyper[hyper["parameter"] == "sampling by method (actual)"]["value"].iloc[0]
    assert "bm25: 1 samples/dataset × 1 repeat(s)" in sampling
    paths = write_hyperparameters(hyper, tmp_path / "report")
    assert (tmp_path / "report" / "hyperparameters.csv").exists()
    assert (tmp_path / "report" / "hyperparameters.md").exists()
    assert (tmp_path / "report" / "hyperparameters_table.png").exists()

    run_path = tmp_path / "run.jsonl"
    run_path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _row(dataset="hotpotqa", sample_id="s1", method="identity", target_energy=10.0, e2e=2.0),
                _row(dataset="hotpotqa", sample_id="s1", method="bm25", ratio=0.5, target_energy=6.0, comp_latency=0.1, comp_energy=0.5, e2e=1.2, actual_ratio=0.5),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    manifest = generate_report(
        [run_path],
        tmp_path / "out",
        config=config,
        models_config=models_config,
        methods_config={},
        experiment_id="toy",
        warmups=1,
        bootstrap_samples=50,
        bootstrap_seed=7,
    )
    assert manifest["rows_ok"] == 2
    assert (tmp_path / "out" / "summary_overall.csv").exists()
    assert (tmp_path / "out" / "summary_macro.csv").exists()
    assert (tmp_path / "out" / "truncation_diagnostics.csv").exists()
    assert (tmp_path / "out" / "included_samples.csv").exists()
    assert (tmp_path / "out" / "bootstrap_ci.csv").exists()
    assert (tmp_path / "out" / "paired_wilcoxon.csv").exists()
    assert manifest["analysis_settings"]["bootstrap_samples"] == 50
    assert manifest["analysis_settings"]["bootstrap_seed"] == 7
    assert manifest["truncation"]["n_trials"] == 2
    assert manifest["sample_manifest"]["unique_samples_by_dataset"] == {"hotpotqa": 1}
    assert manifest["sample_selection"] == "first"
    assert manifest["task_order"] == "sequential"
    assert len(manifest["figures"]["overview"]) > 0
    assert len(manifest["figures"]["by_method"]) > 0


def test_truncation_macro_and_sample_manifest(tmp_path):
    rows = [
        _row(dataset="hotpotqa", sample_id="h1", quality=1.0, target_energy=10.0, finish_reason="length"),
        _row(dataset="hotpotqa", sample_id="h1", method="bm25", ratio=0.5, quality=0.5,
             comp_energy=0.5, target_energy=6.0, actual_ratio=0.5),
        _row(dataset="mbpp", sample_id="m1", quality=1.0, target_energy=20.0),
        _row(dataset="mbpp", sample_id="m1", method="bm25", ratio=0.5, quality=1.0,
             comp_energy=0.5, target_energy=16.0, actual_ratio=0.5),
    ]
    path = tmp_path / "diag.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    agg = aggregate_paths(path)
    trunc = agg["truncation"]
    assert {"dataset", "method", "condition", "n_trials", "n_hit_max_new_tokens",
            "truncated_pct", "finish_reason_counts"}.issubset(trunc.columns)
    base = trunc[(trunc.dataset == "hotpotqa") & (trunc.method == "identity")].iloc[0]
    assert base["n_trials"] == 1 and base["n_hit_max_new_tokens"] == 1
    assert base["truncated_pct"] == pytest.approx(100.0)
    assert base["finish_reason_counts"] == "length=1"
    bm = trunc[(trunc.dataset == "mbpp") & (trunc.method == "bm25")].iloc[0]
    assert bm["n_hit_max_new_tokens"] == 0 and bm["truncated_pct"] == 0.0

    manifest = agg["samples"]
    assert len(manifest) == 2
    h1 = manifest[manifest.sample_id == "h1"].iloc[0]
    assert h1["n_methods"] == 2 and h1["n_trials"] == 2
    assert h1["methods"] == "bm25; identity"

    macro = summarize_macro(agg["summary"])
    row = macro[(macro.method == "bm25") & (macro.metric == "energy_saving_pct")].iloc[0]
    # per-dataset medians: hotpotqa 35% ((10 - 6.5)/10), mbpp 17.5% ((20 - 16.5)/20)
    assert row["n_datasets"] == 2
    assert row["macro_mean_of_dataset_medians"] == pytest.approx((35.0 + 17.5) / 2.0)
    assert row["macro_median_of_dataset_medians"] == pytest.approx((35.0 + 17.5) / 2.0)

    # direct helper also handles legacy rows without finish_reason as not truncated
    truncated_only = build_truncation_diagnostics(agg["raw"])
    assert truncated_only["n_trials"].sum() == 4


def test_bootstrap_ci_and_paired_wilcoxon_outputs(tmp_path):
    rows = []
    for i in range(4):
        sid = f"h{i}"
        rows.append(_row(dataset="hotpotqa", sample_id=sid, quality=1.0, target_energy=10.0))
        rows.append(
            _row(
                dataset="hotpotqa", sample_id=sid, method="bm25", ratio=0.5,
                quality=1.0, comp_energy=1.0, target_energy=4.0, actual_ratio=0.5,
            )
        )
    rows.append(_row(dataset="mbpp", sample_id="m1", quality=1.0, target_energy=20.0))
    rows.append(
        _row(
            dataset="mbpp", sample_id="m1", method="bm25", ratio=0.5,
            quality=1.0, comp_energy=1.0, target_energy=15.0, actual_ratio=0.5,
        )
    )
    path = tmp_path / "stats.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    agg = aggregate_paths(path)
    sample = agg["sample"]

    boot = bootstrap_median_ci_table(
        sample, metrics=["energy_saving_pct"], n_boot=100, seed=123
    )
    assert {"dataset", "method", "condition", "metric", "n", "median",
            "ci_low", "ci_high", "n_boot", "alpha"}.issubset(boot.columns)
    h = boot[(boot.dataset == "hotpotqa") & (boot.method == "bm25")].iloc[0]
    assert h["n"] == 4 and h["median"] == pytest.approx(50.0)
    assert h["ci_low"] <= h["median"] <= h["ci_high"]
    all_row = boot[(boot.dataset == "ALL") & (boot.method == "bm25")].iloc[0]
    assert all_row["n"] == 5
    # deterministic with same seed
    boot2 = bootstrap_median_ci_table(
        sample, metrics=["energy_saving_pct"], n_boot=100, seed=123
    )
    assert boot.equals(boot2)
    # n_boot=0 returns an empty table with the expected header
    empty = bootstrap_median_ci_table(sample, metrics=["energy_saving_pct"], n_boot=0)
    assert empty.empty and "ci_low" in empty.columns

    paired = paired_wilcoxon_table(sample)
    assert {"dataset", "method", "condition", "metric", "n", "median_diff",
            "p_value", "q_value_bh", "significant_fdr_0.05"}.issubset(paired.columns)
    assert "identity" not in set(paired["method"])
    row = paired[
        (paired.dataset == "hotpotqa")
        & (paired.method == "bm25")
        & (paired.metric == "energy_saving_pct")
    ].iloc[0]
    assert row["n"] == 4 and row["n_nonzero"] == 4
    assert row["median_diff"] == pytest.approx(50.0)
    assert 0.0 <= row["p_value"] <= 1.0
    assert row["p_value"] <= row["q_value_bh"] <= 1.0
    assert bool(row["significant_fdr_0.05"]) is False
