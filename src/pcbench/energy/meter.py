"""EnergyMeter — consistent phase energy snapshots for every method.

Typical use in the runner::

    meter = EnergyMeter()
    meter.start()
    s0 = meter.snapshot()
    # ... compression phase ...
    s1 = meter.snapshot()
    # ... target LLM prefill + decode ...
    s2 = meter.snapshot()
    meter.stop()

    compression = s1.delta(s0)
    inference = s2.delta(s1)
    total = s2.delta(s0)

The meter can be used as a context manager (``with EnergyMeter() as meter:``).
"""

from __future__ import annotations

import time
from typing import Optional

from .base import EnergySnapshot, PhaseEnergy
from .cpu import CpuEnergyBackend
from .nvml import NvmlBackend


class EnergyMeter:
    def __init__(
        self,
        device_index: int = 0,
        power_sample_hz: float = 50.0,
        nvml_backend: str = "power_sampler",
        gpu_backend: Optional[object] = None,
        cpu_backend: Optional[object] = None,
    ) -> None:
        """Inject ``gpu_backend`` / ``cpu_backend`` for tests; otherwise NVML + auto CPU.

        ``nvml_backend`` selects the NVML backend when no ``gpu_backend`` is
        injected: ``"power_sampler"`` (default on this project's RTX 2050) or
        ``"counter"``.
        """
        self._gpu = gpu_backend if gpu_backend is not None else NvmlBackend(
            device_index=device_index, sample_hz=power_sample_hz, backend=nvml_backend
        )
        self._cpu = cpu_backend if cpu_backend is not None else CpuEnergyBackend()
        self._started = False
        self._start_wall: Optional[float] = None

    # ---------------------------------------------------------------- props
    @property
    def gpu_backend_name(self) -> str:
        return getattr(self._gpu, "backend", "unknown")

    @property
    def cpu_backend_name(self) -> str:
        return getattr(self._cpu, "backend", "unknown")

    @property
    def cpu_energy_measured(self) -> bool:
        return bool(getattr(self._cpu, "available", False))

    @property
    def cpu_unavailable_reason(self) -> str:
        return getattr(self._cpu, "reason", "")

    @property
    def gpu_device_name(self) -> str:
        return getattr(self._gpu, "device_name", "unknown")

    def identify(self) -> dict:
        info = {
            "gpu_backend": self.gpu_backend_name,
            "gpu_device_name": self.gpu_device_name,
            "cpu_backend": self.cpu_backend_name,
            "cpu_energy_measured": self.cpu_energy_measured,
            "cpu_unavailable_reason": self.cpu_unavailable_reason,
        }
        if hasattr(self._gpu, "identify"):
            info.update(self._gpu.identify())
        return info

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "EnergyMeter":
        if self._started:
            raise RuntimeError("EnergyMeter already started")
        self._gpu.start()
        self._cpu.start()
        self._started = True
        return self

    def snapshot(self) -> EnergySnapshot:
        if not self._started:
            raise RuntimeError("call EnergyMeter.start() before snapshot()")
        t_before = time.perf_counter()
        gpu_j = self._gpu.cumulative_joules()
        cpu_j = self._cpu.cumulative_joules()
        t_after = time.perf_counter()
        # Auxiliary metadata is read after the timestamp so slow NVML calls
        # cannot distort phase durations.
        power = self._gpu.power_w() if hasattr(self._gpu, "power_w") else None
        temp = self._gpu.temp_c() if hasattr(self._gpu, "temp_c") else None
        clock = self._gpu.sm_clock_mhz() if hasattr(self._gpu, "sm_clock_mhz") else None
        return EnergySnapshot(
            timestamp=time.time(),
            monotonic=0.5 * (t_before + t_after),
            gpu_joule=gpu_j,
            cpu_joule=cpu_j,
            gpu_power_w=power,
            gpu_temp_c=temp,
            gpu_sm_clock_mhz=clock,
            cpu_energy_measured=self.cpu_energy_measured,
        )

    def stop(self) -> None:
        if not self._started:
            return
        self._gpu.stop()
        self._cpu.stop()
        self._started = False

    def close(self) -> None:
        self.stop()
        if hasattr(self._gpu, "close"):
            self._gpu.close()

    def __enter__(self) -> "EnergyMeter":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
