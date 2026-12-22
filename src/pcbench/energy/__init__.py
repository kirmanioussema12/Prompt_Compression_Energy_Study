"""Energy measurement module: NVML GPU backend, CPU best-effort backend, meter."""

from .base import EnergySnapshot, PhaseEnergy
from .cpu import CpuEnergyBackend
from .meter import EnergyMeter
from .nvml import NvmlBackend, trapezoid_integral

__all__ = [
    "EnergyMeter",
    "EnergySnapshot",
    "PhaseEnergy",
    "NvmlBackend",
    "CpuEnergyBackend",
    "trapezoid_integral",
]
