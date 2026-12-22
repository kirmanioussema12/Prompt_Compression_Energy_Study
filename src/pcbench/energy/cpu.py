"""CPU energy backend (best effort, never fabricated).

- Linux / WSL2: Intel RAPL via the powercap sysfs interface
  (``/sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj``), summing the
  package domains.  Falls back to ``pyRAPL`` if it is installed and sysfs is not
  readable.
- Windows: no native laptop RAPL interface.  LibreHardwareMonitor can expose
  CPU package power over WMI, but that requires the third-party tool to be
  running; until then CPU energy is reported as unavailable
  (``available == False``) and callers must mark ``cpu_energy_measured=False``.
  CPU time / utilisation can still be logged by the runner.
"""

from __future__ import annotations

import glob
import os
import time
from typing import List, Optional, Tuple


class CpuEnergyBackend:
    """Cumulative CPU energy reader.  ``available`` tells whether it works."""

    def __init__(self, rail_glob: str = "/sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj") -> None:
        self.available = False
        self.backend = "unavailable"
        self.reason = ""
        self._rail_paths: List[str] = []
        self._pyrapl = None
        self._start_pyrapl_result = None
        self._started = False
        self._start_uj: Optional[int] = None

        # 1) RAPL sysfs (Linux / WSL2)
        rails = self._find_package_rails(rail_glob)
        if rails:
            self._rail_paths = rails
            self.available = True
            self.backend = "intel_rapl_sysfs"
            return

        # 2) optional pyRAPL fallback (Linux)
        try:
            import pyRAPL  # type: ignore

            pyRAPL.setup()
            self._pyrapl = pyRAPL
            self.available = True
            self.backend = "pyrapl"
            return
        except Exception:
            pass

        self.reason = (
            "no CPU energy backend available on this platform "
            "(Linux RAPL sysfs / pyRAPL not found; Windows requires "
            "LibreHardwareMonitor, not configured)"
        )

    @staticmethod
    def _find_package_rails(pattern: str) -> List[str]:
        rails: List[str] = []
        for path in sorted(glob.glob(pattern)):
            # keep only package domains (not sub-domains like dram/core)
            name_file = os.path.join(os.path.dirname(path), "name")
            try:
                with open(name_file, "r", encoding="utf-8") as fh:
                    name = fh.read().strip()
            except OSError:
                continue
            if name.startswith("package-"):
                rails.append(path)
        return rails

    def _read_rapl_uj(self) -> Optional[int]:
        total = 0
        for path in self._rail_paths:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    total += int(fh.read().strip())
            except (OSError, ValueError):
                return None
        return total

    def start(self) -> None:
        self._started = True
        if not self.available:
            return
        if self.backend == "intel_rapl_sysfs":
            self._start_uj = self._read_rapl_uj()
        elif self.backend == "pyrapl" and self._pyrapl is not None:
            meter = self._pyrapl.Energy(Label="package")
            meter.begin()
            self._start_pyrapl_result = meter

    def cumulative_joules(self) -> Optional[float]:
        if not self.available:
            return None
        if self.backend == "intel_rapl_sysfs":
            now_uj = self._read_rapl_uj()
            if now_uj is None or self._start_uj is None:
                return None
            # energy_uj wraps at max_energy_range_uj (often 2**32); keep simple
            delta = now_uj - self._start_uj
            if delta < 0:
                wrap = 0
                for path in self._rail_paths:
                    try:
                        with open(os.path.join(os.path.dirname(path), "max_energy_range_uj")) as fh:
                            wrap += int(fh.read().strip())
                    except (OSError, ValueError):
                        wrap = 0
                        break
                delta += wrap
            return delta / 1_000_000.0
        if self.backend == "pyrapl" and self._start_pyrapl_result is not None:
            try:
                result = self._start_pyrapl_result.end()
                if isinstance(result, tuple):
                    result = result[0]
                return float(result) / 1_000_000.0
            except Exception:
                return None
        return None

    def stop(self) -> None:
        self._started = False
