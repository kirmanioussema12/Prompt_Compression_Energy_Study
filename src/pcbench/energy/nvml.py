"""GPU energy measurement through NVIDIA Management Library (NVML).

Two backends are implemented:

1. ``power_sampler`` (project default) — a background thread reads
   instantaneous power (``nvmlDeviceGetPowerUsage``, mW) at ~50 Hz and
   integrates it over time with the trapezoidal rule.  The sampler runs
   *during* the workload and its result is independent of how often snapshots
   are taken.

2. ``counter`` — cumulative millijoule counter
   (``nvmlDeviceGetTotalEnergyConsumption``).  On paper this is preferable
   because it is a hardware counter with no sampling error.  However, on the
   RTX 2050 laptop GPU used for Step 1 validation the counter was found to be
   unreliable (same 5 s workload returned 102–194 J across repeated runs, and
   one 3 s run returned 1640 J ≈ 545 W, far above the 45 W enforced limit),
   while 50 Hz power sampling gave consistent, plausible values.  Hence the
   project default is the sampler; the counter remains available via
   ``backend="counter"`` for machines where it is trustworthy.

The chosen backend is always recorded (``NvmlBackend.backend``).
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Sequence


def is_plausible_power(power_w: Optional[float], limit_w: Optional[float], margin: float = 1.5) -> bool:
    """Reject None/negative readings and spikes above ``margin * limit_w``."""
    if power_w is None or power_w < 0:
        return False
    if limit_w is not None and limit_w > 0 and power_w > margin * limit_w:
        return False
    return True


def trapezoid_integral(times_s: Sequence[float], powers_w: Sequence[float]) -> float:
    """Integrate power samples (W) over timestamps (s) -> energy (J)."""
    if len(times_s) != len(powers_w):
        raise ValueError("times_s and powers_w must have the same length")
    if len(times_s) < 2:
        return 0.0
    energy = 0.0
    for i in range(1, len(times_s)):
        dt = times_s[i] - times_s[i - 1]
        if dt < 0:
            raise ValueError("times_s must be non-decreasing")
        energy += 0.5 * (powers_w[i] + powers_w[i - 1]) * dt
    return energy


class NvmlBackend:
    """NVML-based GPU energy backend (power sampler by default)."""

    VALID_BACKENDS = ("power_sampler", "counter")

    def __init__(
        self,
        device_index: int = 0,
        sample_hz: float = 50.0,
        backend: str = "power_sampler",
    ) -> None:
        import pynvml  # nvidia-ml-py

        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"backend must be one of {self.VALID_BACKENDS}, got {backend!r}")

        self._pynvml = pynvml
        self.device_index = device_index
        self.sample_hz = sample_hz
        self.requested_backend = backend

        pynvml.nvmlInit()
        self._owns_init = True
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.device_name = self._decode(pynvml.nvmlDeviceGetName(self.handle))

        self._counter_supported = self._probe_counter()
        if backend == "counter" and not self._counter_supported:
            self.backend = "power_sampler"
        else:
            self.backend = backend

        # NVML occasionally reports absurd power values (we observed 748 W on
        # this 45 W laptop GPU for the first ~0.2 s after initialisation).
        # Samples above 1.5 x the enforced power limit are treated as invalid.
        self._power_limit_w = self._read_power_limit_w()

        # sampler state
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._integrated_j = 0.0
        self._last_t: Optional[float] = None
        self._last_p_w: Optional[float] = None

        # counter state
        self._start_counter_j: Optional[float] = None

        self._started = False
        # warm up NVML calls so the first snapshot is not delayed
        self._warm_up()

    # ------------------------------------------------------------------ info
    @staticmethod
    def _decode(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def _warm_up(self) -> None:
        # Retry until power reporting is plausible (absorbs the startup glitch).
        self._wait_valid_power(1.0)
        self.temp_c()
        self.sm_clock_mhz()
        if self._counter_supported:
            self._read_counter_joules()

    def _wait_valid_power(self, timeout_s: float = 1.5) -> Optional[float]:
        deadline = time.perf_counter() + timeout_s
        while True:
            p = self.power_w()
            if p is not None:
                return p
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.02)

    def _probe_counter(self) -> bool:
        try:
            self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            return True
        except Exception:
            return False

    @property
    def counter_supported(self) -> bool:
        return self._counter_supported

    def _raw_power_w(self) -> Optional[float]:
        try:
            return float(self._pynvml.nvmlDeviceGetPowerUsage(self.handle)) / 1000.0
        except Exception:
            return None

    def power_w(self) -> Optional[float]:
        """Instantaneous GPU power in W, or None if unreadable/implausible."""
        p = self._raw_power_w()
        if not is_plausible_power(p, self._power_limit_w):
            return None
        return p

    def _read_power_limit_w(self) -> Optional[float]:
        for fn in ("nvmlDeviceGetPowerManagementLimit", "nvmlDeviceGetEnforcedPowerLimit"):
            try:
                value = getattr(self._pynvml, fn)(self.handle)
                return float(value) / 1000.0
            except Exception:
                continue
        return None

    def power_limit_w(self) -> Optional[float]:
        return self._power_limit_w

    def temp_c(self) -> Optional[float]:
        try:
            return float(
                self._pynvml.nvmlDeviceGetTemperature(
                    self.handle, self._pynvml.NVML_TEMPERATURE_GPU
                )
            )
        except Exception:
            return None

    def sm_clock_mhz(self) -> Optional[float]:
        try:
            return float(
                self._pynvml.nvmlDeviceGetClockInfo(self.handle, self._pynvml.NVML_CLOCK_SM)
            )
        except Exception:
            return None

    def identify(self) -> dict:
        return {
            "device_name": self.device_name,
            "device_index": self.device_index,
            "backend": self.backend,
            "requested_backend": self.requested_backend,
            "counter_supported": self._counter_supported,
            "power_limit_w": self.power_limit_w(),
        }

    # --------------------------------------------------------------- counter
    def _read_counter_joules(self) -> Optional[float]:
        try:
            return float(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)) / 1000.0
        except Exception:
            return None

    # --------------------------------------------------------------- sampler
    def _sampler_loop(self) -> None:
        interval = 1.0 / self.sample_hz if self.sample_hz > 0 else 0.02
        while not self._stop_event.is_set():
            t = time.perf_counter()
            p = self.power_w()
            if p is not None:
                with self._lock:
                    if self._last_t is not None and self._last_p_w is not None:
                        dt = t - self._last_t
                        if dt > 0:
                            self._integrated_j += 0.5 * (p + self._last_p_w) * dt
                    self._last_t = t
                    self._last_p_w = p
            elapsed = time.perf_counter() - t
            self._stop_event.wait(max(0.0, interval - elapsed))

    def _sampler_snapshot_joules(self) -> float:
        with self._lock:
            energy = self._integrated_j
            if self._last_t is not None and self._last_p_w is not None:
                dt = time.perf_counter() - self._last_t
                if dt > 0:
                    energy += self._last_p_w * dt
            return energy

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._started:
            raise RuntimeError("NvmlBackend already started")
        self._started = True
        if self.backend == "counter":
            self._start_counter_j = self._read_counter_joules()
            if self._start_counter_j is None:  # counter vanished -> fall back
                self.backend = "power_sampler"
        if self.backend == "power_sampler":
            with self._lock:
                self._integrated_j = 0.0
                self._last_t = None
                self._last_p_w = None
            # establish a first valid sample before the sampler thread takes over
            first_p = self._wait_valid_power(1.5)
            if first_p is not None:
                with self._lock:
                    self._last_t = time.perf_counter()
                    self._last_p_w = first_p
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._sampler_loop, name="nvml-power-sampler", daemon=True
            )
            self._thread.start()

    def cumulative_joules(self) -> Optional[float]:
        """Energy consumed since ``start()`` in joules."""
        if not self._started:
            raise RuntimeError("call start() first")
        if self.backend == "counter":
            now_j = self._read_counter_joules()
            if now_j is None or self._start_counter_j is None:
                return None
            return max(0.0, now_j - self._start_counter_j)
        return self._sampler_snapshot_joules()

    def stop(self) -> None:
        if not self._started:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._started = False

    def close(self) -> None:
        self.stop()
        if self._owns_init:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._owns_init = False
