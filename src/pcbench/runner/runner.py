"""Experiment runner: method blocks, warmups, repeats, resumable JSONL output.

Method blocks remain outermost so only one compressor is loaded at a time, but
the trial order within a method can be deterministically randomized
(``task_order: randomized`` + ``seed``) to spread time/thermal drift across
conditions, datasets, samples and repeats.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from pcbench.compressors.base import BaseCompressor
from pcbench.energy import EnergyMeter
from pcbench.models.gpu_utils import free_cuda_memory

from .conditions import Condition, build_conditions
from .pipeline import run_trial


def _ratio_key(value) -> Optional[float]:
    return None if value is None else round(float(value), 4)


def row_key(row: Dict) -> tuple:
    return (
        row.get("experiment_id"),
        row.get("dataset"),
        row.get("sample_id"),
        row.get("method"),
        _ratio_key(row.get("keep_ratio_target")),
        int(row.get("repeat", 0)),
    )


def load_completed_keys(out_path) -> set:
    path = Path(out_path)
    keys = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "ok":
                keys.add(row_key(rec))
    return keys


def default_meter_factory(config: Dict) -> Callable[[], EnergyMeter]:
    energy_cfg = config.get("energy", {}) or {}
    hz = float(energy_cfg.get("power_sample_hz", 50.0))
    backend = str(energy_cfg.get("gpu_backend", "power_sampler"))

    def _factory() -> EnergyMeter:
        return EnergyMeter(power_sample_hz=hz, nvml_backend=backend)

    return _factory


def run_experiment(
    config: Dict,
    samples_by_dataset: Dict[str, Sequence],
    out_path,
    target,
    *,
    compressor_factory: Callable[[str], BaseCompressor],
    meter_factory: Optional[Callable[[], EnergyMeter]] = None,
    resume: bool = True,
    log: Callable[[str], None] = print,
) -> Dict:
    """Run the configured condition grid and append raw rows to ``out_path``.

    Method blocks are outermost so only one compressor is loaded at a time.  The
    target model stays loaded for the whole run.  Existing ``status == "ok"``
    rows are skipped on resume.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        out_path.write_text("", encoding="utf-8")
    experiment_id = str(config.get("name", "experiment"))
    methods: List[str] = list(config["methods"])
    datasets: List[str] = list(config["datasets"])
    keep_ratios = list(config.get("keep_ratios", [0.75, 0.50, 0.25]))
    repeats = int(config.get("repeats", 1))
    warmups = int(config.get("warmups", 0))
    seed = int(config.get("seed", 42))
    sample_selection = str(config.get("sample_selection", "first")).strip().lower()
    if sample_selection not in {"first", "random"}:
        raise ValueError("sample_selection must be 'first' or 'random'")
    task_order = str(config.get("task_order", "sequential")).strip().lower()
    if task_order not in {"sequential", "randomized"}:
        raise ValueError("task_order must be 'sequential' or 'randomized'")
    decoding = config.get("decoding", {}) or {}
    do_sample = bool(decoding.get("do_sample", False))
    temperature = float(decoding.get("temperature", 1.0))
    top_p = float(decoding.get("top_p", 1.0))
    max_new_tokens_map = decoding.get("max_new_tokens", {}) or {}
    default_max_new = int(decoding.get("default_max_new_tokens", 256))
    system_prompt = decoding.get("system_prompt")

    all_conditions = build_conditions(methods, keep_ratios)
    conditions_by_method: Dict[str, List[Condition]] = {}
    for cond in all_conditions:
        conditions_by_method.setdefault(cond.method, []).append(cond)

    completed = load_completed_keys(out_path) if resume else set()

    # ---- target warmup (unmeasured) ----
    if warmups > 0:
        log(f"[warmup] target model x{warmups}")
        for _ in range(warmups):
            try:
                target.generate(
                    "Warmup context for the benchmark target model.",
                    "Reply with one word.",
                    max_new_tokens=8,
                    do_sample=do_sample,
                )
            except Exception as exc:  # warmup failure is non-fatal but visible
                log(f"[warn] target warmup failed: {type(exc).__name__}: {exc}")
                break

    meter_factory = meter_factory or default_meter_factory(config)
    meter = meter_factory()
    meter.start()

    # shortest available sample is enough to initialise compressor kernels
    warmup_sample = None
    for ds in datasets:
        for sample in samples_by_dataset.get(ds, []):
            if warmup_sample is None or len(sample.context) < len(warmup_sample.context):
                warmup_sample = sample

    written_ok = 0
    written_err = 0
    written_truncated = 0
    skipped = 0
    t_start = time.perf_counter()
    try:
        with out_path.open("a", encoding="utf-8") as fh:
            for method in methods:
                conditions = conditions_by_method.get(method, [])
                # Build the full task list for this method first; shuffle it
                # deterministically if requested (before filtering completed
                # rows so resume keeps the same order), then skip instantiating
                # a compressor if everything is already done.
                method_tasks = []
                for cond in conditions:
                    for ds in datasets:
                        samples = samples_by_dataset.get(ds, [])
                        max_new = int(max_new_tokens_map.get(ds, default_max_new))
                        for sample in samples:
                            for repeat in range(repeats):
                                cand = {
                                    "experiment_id": experiment_id,
                                    "dataset": ds,
                                    "sample_id": sample.sample_id,
                                    "method": method,
                                    "keep_ratio_target": cond.keep_ratio,
                                    "repeat": repeat,
                                }
                                key = row_key(cand)
                                method_tasks.append(
                                    (cond, ds, sample, repeat, max_new, key)
                                )
                if task_order == "randomized":
                    random.Random(f"{seed}:{method}:task-order").shuffle(method_tasks)
                tasks = []
                for task in method_tasks:
                    if task[-1] in completed:
                        skipped += 1
                    else:
                        tasks.append(task)
                if not tasks:
                    log(f"[skip] method={method}: all {len(conditions)} condition(s) already complete")
                    continue

                log(
                    f"[method] {method}: {len(tasks)} pending trial(s) "
                    f"across {len(conditions)} condition(s)"
                )
                compressor = compressor_factory(method)
                t_method = time.perf_counter()
                try:
                    # compressor warmup (unmeasured)
                    if warmups > 0 and warmup_sample is not None:
                        first_ratio = next(
                            (c.keep_ratio for c in conditions if c.keep_ratio is not None),
                            1.0,
                        )
                        for _ in range(warmups):
                            try:
                                compressor.compress(
                                    warmup_sample.context, warmup_sample.query, first_ratio
                                )
                            except Exception as exc:
                                log(
                                    f"[warn] compressor warmup failed for {method}: "
                                    f"{type(exc).__name__}: {exc}"
                                )
                                break

                    for cond, ds, sample, repeat, max_new, key in tasks:
                        row = run_trial(
                            target,
                            compressor,
                            sample,
                            experiment_id=experiment_id,
                            method=method,
                            keep_ratio_target=cond.keep_ratio,
                            repeat=repeat,
                            max_new_tokens=max_new,
                            do_sample=do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            meter=meter,
                            system_prompt=system_prompt,
                        )
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        completed.add(key)
                        if row["status"] == "ok":
                            written_ok += 1
                            if row.get("hit_max_new_tokens"):
                                written_truncated += 1
                        else:
                            written_err += 1
                            free_cuda_memory(getattr(target, "device", None))
                        elapsed = time.perf_counter() - t_start
                        score = row.get("quality_score")
                        score_s = "None" if score is None else f"{score:.3f}"
                        energy = row.get("total_energy_gpu_j")
                        energy_s = "None" if energy is None else f"{energy:.2f}J"
                        log(
                            f"  {row['run_id']} | status={row['status']} | "
                            f"tokens {row['prompt_tokens_original']}->{row['prompt_tokens_compressed']} | "
                            f"out={row['output_tokens']} | q={score_s} | E={energy_s} | "
                            f"e2e={elapsed:.0f}s elapsed"
                            + (" | TRUNCATED@max_new_tokens" if row.get("hit_max_new_tokens") else "")
                            + (f" | ERROR: {row['error']}" if row["status"] != "ok" else "")
                        )
                finally:
                    try:
                        compressor.close()
                    except Exception:
                        pass
                    del compressor
                    free_cuda_memory(getattr(target, "device", None))
                    log(f"[method-done] {method}: {time.perf_counter() - t_method:.1f}s")
    finally:
        try:
            meter.stop()
        finally:
            if hasattr(meter, "close"):
                try:
                    meter.close()
                except Exception:
                    pass

    summary = {
        "experiment_id": experiment_id,
        "out_path": str(out_path),
        "written_ok": written_ok,
        "written_error": written_err,
        "written_truncated": written_truncated,
        "skipped_existing": skipped,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "seed": seed,
        "sample_selection": sample_selection,
        "task_order": task_order,
        "meter": meter.identify() if hasattr(meter, "identify") else {},
    }
    log(
        f"[done] ok={written_ok} error={written_err} skipped={skipped} "
        f"elapsed={summary['elapsed_s']}s -> {out_path}"
    )
    return summary
