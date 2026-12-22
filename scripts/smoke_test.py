"""Step 1 smoke test: validate the energy meter on the real GPU.

Runs a dummy ~2 s GPU workload (fp16 matmul loop) and checks that the measured
energy is consistent with ``mean_power * duration``.

Usage:
    python scripts/smoke_test.py [--seconds 2] [--idle-seconds 2]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from pcbench.energy import EnergyMeter


def run_workload(duration_s: float, sample_interval_s: float = 0.05):
    """Put the GPU under a heavy, steady fp16 matmul load for ``duration_s`` seconds.

    2048x2048 matmuls keep the SMs busy enough for power to be roughly steady
    (a few 8 MB tensors fit comfortably in 4 GB VRAM).  Returns
    ``(start_snapshot, end_snapshot, samples, info)`` where samples are
    ``EnergySnapshot`` objects taken periodically during the workload.
    """
    device = torch.device("cuda")
    a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    # warm up so clocks/allocator are ready before measurement
    for _ in range(4):
        c = a @ b
    torch.cuda.synchronize()

    with EnergyMeter() as meter:
        start = meter.snapshot()
        samples = []
        next_sample = time.perf_counter() + sample_interval_s
        while True:
            c = a @ b
            torch.cuda.synchronize()
            now = time.perf_counter()
            if now >= next_sample:
                samples.append(meter.snapshot())
                next_sample = now + sample_interval_s
            if now - start.monotonic >= duration_s:
                break
        end = meter.snapshot()
        info = meter.identify()
    return start, end, samples, info


def measure_idle(idle_seconds: float):
    """Measure average idle GPU power over ``idle_seconds`` (GPU untouched)."""
    with EnergyMeter() as meter:
        a = meter.snapshot()
        time.sleep(idle_seconds)
        b = meter.snapshot()
        info = meter.identify()
    phase = b.delta(a)
    idle_w = None
    if phase.gpu_joule is not None and phase.duration_s > 0:
        idle_w = phase.gpu_joule / phase.duration_s
    return idle_w, phase, info


def main() -> int:
    parser = argparse.ArgumentParser(description="Energy meter smoke test (dummy GPU workload)")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--idle-seconds", type=float, default=2.0)
    parser.add_argument("--tolerance", type=float, default=0.35,
                        help="allowed relative error between measured and power x time")
    parser.add_argument("--out", type=str,
                        default="experiments/results/step1_energy_smoke.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available", file=sys.stderr)
        return 2

    print("== Step 1 energy smoke test ==")
    print(f"torch {torch.__version__} | device {torch.cuda.get_device_name(0)}")

    # 1) idle baseline
    idle_w, idle_phase, idle_info = measure_idle(args.idle_seconds)
    print("\n-- NVML identification --")
    for k, v in idle_info.items():
        print(f"  {k}: {v}")
    print("\n-- Idle baseline --")
    print(f"  duration: {idle_phase.duration_s:.3f} s")
    print(f"  GPU energy: {idle_phase.gpu_joule:.3f} J" if idle_phase.gpu_joule is not None else "  GPU energy: n/a")
    print(f"  average idle GPU power: {idle_w:.3f} W" if idle_w is not None else "  average idle GPU power: n/a")
    print(f"  CPU energy measured: {idle_info['cpu_energy_measured']}")

    # 2) workload
    print(f"\n-- Dummy GPU workload (~{args.seconds} s of fp16 2048x2048 matmuls) --")
    start, end, samples, info = run_workload(args.seconds)
    phase = end.delta(start)
    powers = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]
    mean_power_w = statistics.fmean(powers) if powers else None
    measured_j = phase.gpu_joule
    expected_j = mean_power_w * phase.duration_s if mean_power_w is not None else None
    ratio = (measured_j / expected_j) if (measured_j and expected_j) else None
    rel_err = (abs(measured_j - expected_j) / expected_j) if (measured_j is not None and expected_j) else None
    ok = bool(
        measured_j is not None
        and measured_j > 0
        and rel_err is not None
        and rel_err <= args.tolerance
    )

    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "backend": info.get("gpu_backend"),
        "counter_supported": info.get("counter_supported"),
        "power_limit_w": info.get("power_limit_w"),
        "cpu_backend": info.get("cpu_backend"),
        "cpu_energy_measured": info.get("cpu_energy_measured"),
        "cpu_unavailable_reason": info.get("cpu_unavailable_reason"),
        "idle": {
            "duration_s": idle_phase.duration_s,
            "gpu_joule": idle_phase.gpu_joule,
            "idle_power_w": idle_w,
        },
        "workload": {
            "duration_s": phase.duration_s,
            "gpu_joule_measured": measured_j,
            "mean_power_w": mean_power_w,
            "expected_joule_power_x_time": expected_j,
            "ratio_measured_over_expected": ratio,
            "relative_error_pct": (rel_err * 100.0) if rel_err is not None else None,
            "power_samples": len(powers),
            "gpu_temp_start_c": start.gpu_temp_c,
            "gpu_temp_end_c": end.gpu_temp_c,
            "sm_clock_avg_mhz": (
                statistics.fmean([s.gpu_sm_clock_mhz for s in samples if s.gpu_sm_clock_mhz is not None])
                if any(s.gpu_sm_clock_mhz is not None for s in samples) else None
            ),
            "verdict": "PASS" if ok else "FAIL",
            "tolerance": args.tolerance,
        },
    }

    print(f"  duration: {phase.duration_s:.3f} s")
    print(f"  measured GPU energy: {measured_j:.3f} J" if measured_j is not None else "  measured GPU energy: n/a")
    print(f"  mean GPU power (samples): {mean_power_w:.3f} W" if mean_power_w is not None else "  mean GPU power: n/a")
    print(f"  power x time: {expected_j:.3f} J" if expected_j is not None else "  power x time: n/a")
    print(f"  ratio measured/expected: {ratio:.3f}" if ratio is not None else "  ratio: n/a")
    print(f"  relative error: {rel_err*100:.1f}% (tolerance {args.tolerance*100:.0f}%)" if rel_err is not None else "  relative error: n/a")
    print(f"  GPU temp: {start.gpu_temp_c} C -> {end.gpu_temp_c} C")
    print(f"  verdict: {'PASS' if ok else 'FAIL'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport saved: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
