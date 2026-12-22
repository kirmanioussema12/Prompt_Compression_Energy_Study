"""Core data types for energy measurement.

Everything the runner records is expressed in joules (float) and seconds.
Values are ``None`` when a backend cannot measure a quantity — we never
fabricate energy numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EnergySnapshot:
    """Cumulative energy readings taken at one point in time.

    ``gpu_joule`` / ``cpu_joule`` are cumulative since ``EnergyMeter.start()``
    (i.e. they always start at 0.0 for a fresh meter run).  Therefore the
    energy consumed during a phase is simply the difference of two snapshots.
    """

    timestamp: float                 # wall-clock time (time.time())
    monotonic: float                 # time.perf_counter() for durations
    gpu_joule: Optional[float]       # cumulative GPU energy since meter start
    cpu_joule: Optional[float]       # cumulative CPU energy since meter start
    gpu_power_w: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    gpu_sm_clock_mhz: Optional[float] = None
    cpu_energy_measured: bool = False

    def delta(self, earlier: "EnergySnapshot") -> "PhaseEnergy":
        """Energy and duration between ``earlier`` and this snapshot."""
        gpu = None
        if self.gpu_joule is not None and earlier.gpu_joule is not None:
            gpu = self.gpu_joule - earlier.gpu_joule
        cpu = None
        if self.cpu_joule is not None and earlier.cpu_joule is not None:
            cpu = self.cpu_joule - earlier.cpu_joule
        return PhaseEnergy(
            duration_s=self.monotonic - earlier.monotonic,
            gpu_joule=gpu,
            cpu_joule=cpu,
        )


@dataclass(frozen=True)
class PhaseEnergy:
    """Energy consumed during a single phase (compression, prefill, decode...)."""

    duration_s: float
    gpu_joule: Optional[float]
    cpu_joule: Optional[float]

    @property
    def total_joule(self) -> Optional[float]:
        """GPU + CPU when at least one is measured; None if neither is."""
        if self.gpu_joule is None and self.cpu_joule is None:
            return None
        return (self.gpu_joule or 0.0) + (self.cpu_joule or 0.0)
