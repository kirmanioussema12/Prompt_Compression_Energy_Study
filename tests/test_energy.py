"""Unit tests for the energy module (no GPU required: fake backends)."""

from __future__ import annotations

import pytest

from pcbench.energy import (
    EnergyMeter,
    EnergySnapshot,
    PhaseEnergy,
    trapezoid_integral,
)
from pcbench.energy.nvml import is_plausible_power


def test_is_plausible_power():
    assert is_plausible_power(3.0, 45.0) is True
    assert is_plausible_power(60.0, 45.0) is True      # 1.33x limit: allowed
    assert is_plausible_power(748.0, 45.0) is False    # startup glitch
    assert is_plausible_power(None, 45.0) is False
    assert is_plausible_power(-1.0, 45.0) is False
    assert is_plausible_power(3.0, None) is True        # unknown limit: accept
    assert is_plausible_power(3.0, 0.0) is True


def test_trapezoid_integral_constant_power():
    times = [0.0, 0.5, 1.0, 2.0]
    powers = [10.0, 10.0, 10.0, 10.0]
    assert trapezoid_integral(times, powers) == pytest.approx(20.0)


def test_trapezoid_integral_ramp():
    # power ramps 0 -> 10 W over 2 s => triangle area = 10 J
    assert trapezoid_integral([0.0, 2.0], [0.0, 10.0]) == pytest.approx(10.0)


def test_trapezoid_integral_degenerate():
    assert trapezoid_integral([], []) == 0.0
    assert trapezoid_integral([0.0], [5.0]) == 0.0
    with pytest.raises(ValueError):
        trapezoid_integral([0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        trapezoid_integral([1.0, 0.0], [1.0, 1.0])


def test_snapshot_delta():
    a = EnergySnapshot(timestamp=1.0, monotonic=10.0, gpu_joule=1.5, cpu_joule=0.5)
    b = EnergySnapshot(timestamp=2.0, monotonic=12.5, gpu_joule=4.0, cpu_joule=None)
    phase = b.delta(a)
    assert phase.duration_s == pytest.approx(2.5)
    assert phase.gpu_joule == pytest.approx(2.5)
    assert phase.cpu_joule is None
    assert phase.total_joule == pytest.approx(2.5)


def test_phase_total_joule():
    assert PhaseEnergy(1.0, 2.0, 3.0).total_joule == pytest.approx(5.0)
    assert PhaseEnergy(1.0, None, None).total_joule is None
    assert PhaseEnergy(1.0, None, 1.5).total_joule == pytest.approx(1.5)


class FakeGpu:
    backend = "fake_counter"
    device_name = "Fake GPU"

    def __init__(self):
        self.started = False
        self.stopped = False
        self.energy_j = 0.0
        self.step_j = 2.5

    def start(self):
        self.started = True
        self.energy_j = 0.0

    def cumulative_joules(self):
        self.energy_j += self.step_j
        return self.energy_j

    def power_w(self):
        return 30.0

    def temp_c(self):
        return 55.0

    def sm_clock_mhz(self):
        return 1500.0

    def stop(self):
        self.stopped = True


class FakeCpu:
    def __init__(self, available=True):
        self.available = available
        self.backend = "fake_cpu" if available else "unavailable"
        self.reason = "" if available else "no backend"
        self.value = 0.0

    def start(self):
        self.value = 0.0

    def cumulative_joules(self):
        if not self.available:
            return None
        self.value += 0.25
        return self.value

    def stop(self):
        pass


def _make_meter(gpu=None, cpu=None):
    # Avoid instantiating the real backends: pass fakes explicitly.
    return EnergyMeter(gpu_backend=gpu or FakeGpu(), cpu_backend=cpu or FakeCpu())


def test_meter_requires_start():
    meter = _make_meter()
    with pytest.raises(RuntimeError):
        meter.snapshot()


def test_meter_phase_deltas_and_cpu():
    gpu, cpu = FakeGpu(), FakeCpu(available=True)
    meter = _make_meter(gpu, cpu)
    meter.start()
    s0 = meter.snapshot()
    s1 = meter.snapshot()
    s2 = meter.snapshot()
    meter.stop()

    assert s0.gpu_joule == pytest.approx(2.5)
    compression = s1.delta(s0)
    assert compression.gpu_joule == pytest.approx(2.5)
    assert compression.cpu_joule == pytest.approx(0.25)
    assert compression.total_joule == pytest.approx(2.75)

    inference = s2.delta(s1)
    total = s2.delta(s0)
    assert inference.gpu_joule == pytest.approx(2.5)
    assert total.gpu_joule == pytest.approx(5.0)
    assert total.duration_s >= 0.0
    assert gpu.started and gpu.stopped


def test_meter_cpu_unavailable_is_not_fabricated():
    gpu, cpu = FakeGpu(), FakeCpu(available=False)
    meter = _make_meter(gpu, cpu)
    meter.start()
    s0 = meter.snapshot()
    s1 = meter.snapshot()
    meter.stop()
    phase = s1.delta(s0)
    assert s0.cpu_joule is None
    assert phase.cpu_joule is None
    assert phase.total_joule == pytest.approx(phase.gpu_joule)
    assert meter.cpu_energy_measured is False
    assert meter.cpu_unavailable_reason


def test_meter_identify():
    meter = _make_meter()
    info = meter.identify()
    assert info["gpu_backend"] == "fake_counter"
    assert info["gpu_device_name"] == "Fake GPU"
    assert "cpu_energy_measured" in info


def test_meter_context_manager():
    gpu = FakeGpu()
    meter = _make_meter(gpu=gpu)
    with meter as m:
        assert m is meter
        m.snapshot()
    assert gpu.stopped is True
