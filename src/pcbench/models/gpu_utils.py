"""Small CUDA helpers: synchronisation, memory stats and cleanup."""

from __future__ import annotations

import gc
from typing import Optional

import torch


def is_cuda_device(device) -> bool:
    return str(device).startswith("cuda") and torch.cuda.is_available()


def device_sync(device) -> None:
    if is_cuda_device(device):
        torch.cuda.synchronize(device)


def reset_peak_memory(device) -> None:
    if is_cuda_device(device):
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device) -> float:
    if not is_cuda_device(device):
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)


def memory_summary(device) -> dict:
    if not is_cuda_device(device):
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0, "total_mb": 0.0}
    mib = 1024.0 ** 2
    return {
        "allocated_mb": float(torch.cuda.memory_allocated(device)) / mib,
        "reserved_mb": float(torch.cuda.memory_reserved(device)) / mib,
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated(device)) / mib,
        "total_mb": float(torch.cuda.get_device_properties(device).total_memory) / mib,
    }


def free_cuda_memory(device: Optional[object] = None) -> None:
    """Drop cached allocations (useful before loading the next compressor/target)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
