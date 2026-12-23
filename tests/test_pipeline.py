"""Unit tests for the identity baseline, condition grid and resumable pipeline."""

from __future__ import annotations

import json

import pytest

from pcbench.compressors import IdentityCompressor, create_compressor
from pcbench.datasets import PromptSample
from pcbench.models import GenerationResult
from pcbench.runner import build_conditions, load_completed_keys, run_experiment, run_trial


def _sample(dataset="hotpotqa", gold="Paris", meta=None, context="ctx " * 10, query="Where?"):
    return PromptSample(
        sample_id=f"{dataset}_000",
        dataset=dataset,
        task="task",
        context=context,
        query=query,
        gold=gold,
        metric="f1",
        metadata=meta or {},
    )


class FakeMeter:
    gpu_backend_name = "fake"

    def __init__(self):
        self.t = 0.0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        return self

    def stop(self):
        self.stopped = True

    def close(self):
        pass

    def identify(self):
        return {"gpu_backend": "fake"}

    def snapshot(self):
        self.t += 0.1
        from pcbench.energy.base import EnergySnapshot

        return EnergySnapshot(
            timestamp=1.0,
            monotonic=self.t,
            gpu_joule=1.0 + self.t,
            cpu_joule=None,
            gpu_power_w=10.0,
        )


class FakeTarget:
    model_name = "fake-target"
    name = "fake-target"
    device = "cpu"

    def __init__(self, answer="Paris", fail=False):
        self.answer = answer
        self.fail = fail
        self.calls = []

    def count_tokens(self, text):
        return len((text or "").split())

    def format_prompt(self, context, query, system_prompt=None):
        return f"{context}\n\n{query}"

    def generate(self, context, query, max_new_tokens=256, *, do_sample=False, meter=None, **kwargs):
        self.calls.append((context, query, max_new_tokens, do_sample))
        if self.fail:
            raise RuntimeError("boom")
        # fake measured energies advance the meter if supplied
        if meter is not None:
            meter.snapshot()
            meter.snapshot()
        return GenerationResult(
            text=self.answer,
            prompt_tokens=self.count_tokens(context) + self.count_tokens(query),
            output_tokens=3,
            prefill_latency_s=0.2,
            decode_latency_s=0.1,
            e2e_latency_s=0.3,
            prefill_energy_gpu_j=2.0,
            decode_energy_gpu_j=1.0,
            target_energy_gpu_j=3.0,
            peak_gpu_mem_mb=100.0,
            gpu_temp_start_c=50.0,
            gpu_temp_end_c=52.0,
            gpu_backend="fake",
            finish_reason="eos",
            model_name=self.model_name,
            decode_mode="fake",
        )


def test_condition_grid_counts_and_ratios():
    methods = ["identity", "head_tail", "bm25", "selective_context", "llmlingua", "longllmlingua", "llmlingua2"]
    conds = build_conditions(methods, [0.75, 0.50, 0.25])
    assert len(conds) == 19
    identity = [c for c in conds if c.method == "identity"]
    assert len(identity) == 1 and identity[0].keep_ratio is None
    assert identity[0].condition_id == "identity"
    assert len([c for c in conds if c.method == "bm25"]) == 3
    ids = [c.condition_id for c in conds]
    assert "bm25_0.75" in ids and "bm25_0.25" in ids and len(ids) == len(set(ids))
    with pytest.raises(ValueError):
        build_conditions(["bm25"], [0.0])


def test_identity_compressor_and_factory():
    comp = create_compressor("identity")
    assert isinstance(comp, IdentityCompressor)
    text = "Keep this exactly.\n\nSecond paragraph."
    assert comp.compress(text, "query?", 0.25) == text
    with pytest.raises(ValueError):
        create_compressor("nope")


def test_run_trial_identity_quality_and_energy():
    target = FakeTarget()
    meter = FakeMeter()
    sample = _sample()
    row = run_trial(
        target,
        IdentityCompressor(),
        sample,
        experiment_id="exp",
        method="identity",
        keep_ratio_target=None,
        repeat=0,
        max_new_tokens=256,
        meter=meter,
    )
    assert row["status"] == "ok", row["error"]
    assert row["quality_metric"] == "f1" and row["quality_score"] == 1.0
    assert row["context_tokens_original"] == row["context_tokens_compressed"]
    assert row["keep_ratio_actual"] == 1.0
    assert row["prompt_keep_ratio_actual"] == 1.0
    assert row["compression_latency_s"] >= 0
    assert row["compression_energy_gpu_j"] is not None and row["compression_energy_gpu_j"] >= 0
    assert row["target_energy_gpu_j"] == 3.0
    assert row["total_energy_gpu_j"] == pytest.approx(
        row["compression_energy_gpu_j"] + 3.0
    )
    assert row["e2e_latency_s"] == pytest.approx(row["compression_latency_s"] + 0.3)
    assert row["output_text"] == "Paris"
    assert row["repeat"] == 0 and row["method"] == "identity"
    # query passed unchanged
    assert target.calls[0][1] == "Where?"


def test_run_trial_preserves_original_query_when_context_compressed():
    class ToyCompressor:
        name = "toy"

        def compress(self, context, query, keep_ratio):
            # A compressor only sees context/query and returns compressed context;
            # it must not absorb or alter the query.
            return f"short context (ratio={keep_ratio})"

    target = FakeTarget()
    sample = _sample(query="Exact original question?")
    row = run_trial(
        target,
        ToyCompressor(),
        sample,
        experiment_id="exp",
        method="toy",
        keep_ratio_target=0.5,
        repeat=0,
        max_new_tokens=32,
        meter=FakeMeter(),
    )
    assert row["status"] == "ok", row["error"]
    assert target.calls[0][1] == "Exact original question?"
    assert target.calls[0][0] == "short context (ratio=0.5)"
    assert row["context_tokens_compressed"] < row["context_tokens_original"]
    assert row["keep_ratio_actual"] < 1.0


def test_run_trial_records_generation_error():
    row = run_trial(
        FakeTarget(fail=True),
        IdentityCompressor(),
        _sample(),
        experiment_id="exp",
        method="identity",
        keep_ratio_target=None,
        repeat=0,
        max_new_tokens=16,
        meter=FakeMeter(),
    )
    assert row["status"] == "error" and "RuntimeError: boom" in row["error"]
    assert row["quality_score"] is None
    json.dumps(row)  # must serialise cleanly


def test_run_experiment_resume_and_counts(tmp_path):
    samples = {"hotpotqa": [_sample()]}
    config = {
        "name": "unit",
        "datasets": ["hotpotqa"],
        "methods": ["identity"],
        "keep_ratios": [0.5],
        "repeats": 2,
        "warmups": 0,
        "decoding": {"do_sample": False, "max_new_tokens": {"hotpotqa": 16}},
        "energy": {},
    }
    out = tmp_path / "runs.jsonl"
    logs = []
    target = FakeTarget()
    summary = run_experiment(
        config,
        samples,
        out,
        target,
        compressor_factory=lambda m: IdentityCompressor(),
        meter_factory=FakeMeter,
        log=logs.append,
    )
    assert summary["written_ok"] == 2 and summary["written_error"] == 0
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and {r["repeat"] for r in rows} == {0, 1}
    assert len(load_completed_keys(out)) == 2

    # Resume: all complete -> no new target generations, skipped count 2
    calls_before = len(target.calls)
    summary2 = run_experiment(
        config,
        samples,
        out,
        target,
        compressor_factory=lambda m: IdentityCompressor(),
        meter_factory=FakeMeter,
        log=logs.append,
    )
    assert summary2["written_ok"] == 0 and summary2["skipped_existing"] == 2
    assert len(target.calls) == calls_before
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
