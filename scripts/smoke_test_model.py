"""Step 2 smoke test: Qwen2.5-0.5B-Instruct manual prefill/decode with energy.

Downloads (first run) and loads the target model in fp16, runs a warmup, then
generates one answer while measuring prefill/decode latency, GPU energy and
peak VRAM.

Usage:
    python scripts/smoke_test_model.py [--max-new-tokens 64]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch

from pcbench.energy import EnergyMeter
from pcbench.models import HuggingFaceCausalLM
from pcbench.models.gpu_utils import memory_summary


SAMPLE_CONTEXT = (
    "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
    "It is named after the engineer Gustave Eiffel, whose company designed and built the tower "
    "from 1887 to 1889. It was inaugurated on 31 March 1889 and became a global cultural icon "
    "of France. The tower is 330 metres tall and was the tallest man-made structure in the "
    "world until the Chrysler Building was completed in New York in 1930."
)
SAMPLE_QUERY = (
    "Question: In which city is the Eiffel Tower located, and in what year was it completed?\n"
    "Answer briefly."
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2 target-model smoke test")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--out", default="experiments/results/step2_model_smoke.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available", file=sys.stderr)
        return 2

    print("== Step 2 target-model smoke test ==")
    print(f"loading {args.model} (fp16) ...")
    model = HuggingFaceCausalLM(args.model, device="cuda", dtype="float16")
    mem = memory_summary("cuda")
    print(f"  parameters: {model.num_parameters:,}")
    print(f"  VRAM after load: allocated {mem['allocated_mb']:.1f} MB | reserved {mem['reserved_mb']:.1f} MB | total {mem['total_mb']:.0f} MB")

    # Warmup (loads CUDA kernels / allocator); not measured.
    for _ in range(args.warmups):
        model.generate(SAMPLE_CONTEXT, SAMPLE_QUERY, max_new_tokens=8)

    with EnergyMeter() as meter:
        info = meter.identify()
        res = model.generate(
            SAMPLE_CONTEXT,
            SAMPLE_QUERY,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            meter=meter,
        )

    mem_after = memory_summary("cuda")
    ok = bool(
        res.text
        and res.output_tokens >= 1
        and res.prompt_tokens > 0
        and res.prefill_latency_s > 0
        and res.e2e_latency_s > 0
        and res.target_energy_gpu_j is not None
        and res.target_energy_gpu_j > 0
        and res.peak_gpu_mem_mb < 3500.0
    )

    report = {
        "model": args.model,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "params": model.num_parameters,
        "vram_after_load_mb": mem,
        "vram_after_generate_mb": mem_after,
        "energy_backend": info.get("gpu_backend"),
        "cpu_energy_measured": info.get("cpu_energy_measured"),
        "result": dataclasses.asdict(res),
        "decode_tokens_per_s": res.decode_tokens_per_s,
        "prefill_tokens_per_s": res.prefill_tokens_per_s,
        "verdict": "PASS" if ok else "FAIL",
    }

    print("\n-- Result --")
    print(f"  prompt tokens: {res.prompt_tokens} | output tokens: {res.output_tokens} | finish: {res.finish_reason}")
    print(f"  decode backend: {res.decode_mode} | graph available: {model.graph_available}")
    print(f"  prefill: {res.prefill_latency_s:.4f} s | decode: {res.decode_latency_s:.4f} s | e2e: {res.e2e_latency_s:.4f} s")
    if res.decode_tokens_per_s is not None:
        print(f"  decode throughput: {res.decode_tokens_per_s:.1f} tok/s")
    print(f"  GPU energy: prefill {res.prefill_energy_gpu_j:.3f} J | decode {res.decode_energy_gpu_j:.3f} J | target {res.target_energy_gpu_j:.3f} J")
    print(f"  peak GPU memory: {res.peak_gpu_mem_mb:.1f} MB (limit warning 3500 MB)")
    print(f"  GPU temp: {res.gpu_temp_start_c} C -> {res.gpu_temp_end_c} C")
    print(f"  output: {res.text!r}")
    print(f"  verdict: {'PASS' if ok else 'FAIL'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport saved: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
