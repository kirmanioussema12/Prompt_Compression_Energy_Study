"""Single-trial pipeline: compress -> target generate -> evaluate + result row."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, Optional

from pcbench.evaluation import evaluate_prediction


def _sum_optional(*values) -> Optional[float]:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return float(sum(present))


def _prompt_tokens(target, context: str, query: str, system_prompt: Optional[str] = None) -> int:
    if hasattr(target, "format_prompt"):
        try:
            prompt = target.format_prompt(context, query, system_prompt)
            return int(target.count_tokens(prompt))
        except TypeError:
            prompt = target.format_prompt(context, query)
            return int(target.count_tokens(prompt))
    return int(target.count_tokens(context)) + int(target.count_tokens(query))


def run_trial(
    target,
    compressor,
    sample,
    *,
    experiment_id: str,
    method: str,
    keep_ratio_target: Optional[float],
    repeat: int,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    meter=None,
    system_prompt: Optional[str] = None,
) -> Dict:
    """Run one measured compress + generate + evaluate trial and return a result row.

    The meter (if given) must already be started.  Compression and target
    prefill/decode phases each get fresh cumulative-snapshot intervals.
    Errors are captured in ``status`` / ``error`` instead of aborting a long run.
    """
    started_wall = time.time()
    row: Dict = {
        "run_id": (
            f"{experiment_id}:{sample.dataset}:{sample.sample_id}:{method}:"
            f"{'none' if keep_ratio_target is None else f'{keep_ratio_target:.2f}'}:{repeat}"
        ),
        "experiment_id": experiment_id,
        "timestamp": datetime.fromtimestamp(started_wall, tz=timezone.utc).isoformat(),
        "dataset": sample.dataset,
        "task": sample.task,
        "sample_id": sample.sample_id,
        "method": method,
        "keep_ratio_target": keep_ratio_target,
        "keep_ratio_actual": None,
        "prompt_keep_ratio_actual": None,
        "repeat": int(repeat),
        "context_tokens_original": None,
        "context_tokens_compressed": None,
        "prompt_tokens_original": None,
        "prompt_tokens_compressed": None,
        "compression_latency_s": None,
        "compression_energy_gpu_j": None,
        "compression_energy_cpu_j": None,
        "prefill_latency_s": None,
        "prefill_energy_gpu_j": None,
        "prefill_energy_cpu_j": None,
        "decode_latency_s": None,
        "decode_energy_gpu_j": None,
        "decode_energy_cpu_j": None,
        "target_energy_gpu_j": None,
        "e2e_latency_s": None,
        "total_energy_gpu_j": None,
        "total_energy_cpu_j": None,
        "output_tokens": None,
        "finish_reason": None,
        "hit_max_new_tokens": False,
        "decode_mode": None,
        "model_name": getattr(target, "model_name", getattr(target, "name", "")),
        "max_cache_len": getattr(target, "max_cache_len", None),
        "max_new_tokens": int(max_new_tokens),
        "quality_metric": None,
        "quality_score": None,
        "quality_details": None,
        "peak_gpu_mem_mb": None,
        "gpu_temp_start_c": None,
        "gpu_temp_end_c": None,
        "gpu_backend": getattr(meter, "gpu_backend_name", "") if meter is not None else "",
        "status": "error",
        "error": "",
        "output_text": "",
    }

    try:
        original_ctx_tokens = int(target.count_tokens(sample.context))
        original_prompt_tokens = _prompt_tokens(target, sample.context, sample.query, system_prompt)
        row["context_tokens_original"] = original_ctx_tokens
        row["prompt_tokens_original"] = original_prompt_tokens

        # ---- compression phase ----
        comp_start_snap = meter.snapshot() if meter is not None else None
        t0 = time.perf_counter()
        ratio_arg = 1.0 if keep_ratio_target is None else float(keep_ratio_target)
        compressed_context = compressor.compress(sample.context, sample.query, ratio_arg)
        t_comp = time.perf_counter() - t0
        comp_end_snap = meter.snapshot() if meter is not None else None

        if compressed_context is None:
            raise ValueError("compressor returned None")
        compressed_context = str(compressed_context)

        row["compression_latency_s"] = float(t_comp)
        if comp_start_snap is not None and comp_end_snap is not None:
            comp_phase = comp_end_snap.delta(comp_start_snap)
            row["compression_energy_gpu_j"] = comp_phase.gpu_joule
            row["compression_energy_cpu_j"] = comp_phase.cpu_joule

        compressed_ctx_tokens = int(target.count_tokens(compressed_context))
        compressed_prompt_tokens = _prompt_tokens(
            target, compressed_context, sample.query, system_prompt
        )
        row["context_tokens_compressed"] = compressed_ctx_tokens
        row["prompt_tokens_compressed"] = compressed_prompt_tokens
        if original_ctx_tokens > 0:
            row["keep_ratio_actual"] = compressed_ctx_tokens / original_ctx_tokens
        if original_prompt_tokens > 0:
            row["prompt_keep_ratio_actual"] = compressed_prompt_tokens / original_prompt_tokens

        # ---- target prefill + decode ----
        gen = target.generate(
            compressed_context,
            sample.query,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            meter=meter,
            system_prompt=system_prompt,
        )
        row["prefill_latency_s"] = gen.prefill_latency_s
        row["prefill_energy_gpu_j"] = gen.prefill_energy_gpu_j
        row["prefill_energy_cpu_j"] = gen.prefill_energy_cpu_j
        row["decode_latency_s"] = gen.decode_latency_s
        row["decode_energy_gpu_j"] = gen.decode_energy_gpu_j
        row["decode_energy_cpu_j"] = gen.decode_energy_cpu_j
        row["target_energy_gpu_j"] = gen.target_energy_gpu_j
        row["output_tokens"] = int(gen.output_tokens)
        row["finish_reason"] = gen.finish_reason
        row["hit_max_new_tokens"] = str(gen.finish_reason).strip().lower() == "length"
        row["decode_mode"] = gen.decode_mode
        row["model_name"] = gen.model_name or row["model_name"]
        row["peak_gpu_mem_mb"] = gen.peak_gpu_mem_mb
        row["gpu_temp_start_c"] = gen.gpu_temp_start_c
        row["gpu_temp_end_c"] = gen.gpu_temp_end_c
        if gen.gpu_backend:
            row["gpu_backend"] = gen.gpu_backend
        row["output_text"] = gen.text

        row["e2e_latency_s"] = float(row["compression_latency_s"] + gen.e2e_latency_s)
        row["total_energy_gpu_j"] = _sum_optional(
            row["compression_energy_gpu_j"], gen.target_energy_gpu_j
        )
        row["total_energy_cpu_j"] = _sum_optional(
            row["compression_energy_cpu_j"],
            gen.prefill_energy_cpu_j,
            gen.decode_energy_cpu_j,
        )

        # ---- quality evaluation ----
        eval_result = evaluate_prediction(gen.text, sample)
        row["quality_metric"] = eval_result["quality_metric"]
        row["quality_score"] = float(eval_result["quality_score"])
        row["quality_details"] = eval_result["quality_details"]
        row["status"] = "ok"
        row["error"] = ""
    except Exception as exc:  # keep batch running; record clearly
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row
