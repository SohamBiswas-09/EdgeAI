"""Unit tests for AsyncResourceMonitor and trapezoidal energy integration."""

from __future__ import annotations

import time

import pytest

from adaptive_edge.monitors.resource_monitor import (
    AsyncResourceMonitor,
    integrate_energy_joules,
)


def test_integrate_energy_constant_power() -> None:
    # 20 Watts for 2.0 seconds = 40.0 Joules
    energy = integrate_energy_joules([0.0, 1.0, 2.0], [20.0, 20.0, 20.0])
    assert energy is not None
    assert energy == pytest.approx(40.0, rel=1e-6)


def test_integrate_energy_linear_ramp() -> None:
    # Ramp from 10W to 30W over 2s -> average 20W * 2s = 40.0 Joules
    energy = integrate_energy_joules([0.0, 2.0], [10.0, 30.0])
    assert energy is not None
    assert energy == pytest.approx(40.0, rel=1e-6)


def test_integrate_energy_rejects_non_monotonic_timestamps() -> None:
    with pytest.raises(ValueError):
        integrate_energy_joules([1.0, 0.5], [10.0, 10.0])


def test_async_monitor_snapshot_and_window() -> None:
    with AsyncResourceMonitor(gpu_index=0, poll_hz=20.0) as mon:
        snap = mon.get_latest()
        assert snap.cpu_util_pct >= 0.0
        assert snap.ram_used_mb > 0.0

        mon.start_window()
        time.sleep(0.15)
        summary = mon.stop_window()

        assert summary.duration_s >= 0.1
        assert summary.num_samples >= 2
        if snap.gpu_available and summary.gpu_power_mean_w is not None:
            assert summary.gpu_energy_total_j is not None
            assert summary.gpu_energy_total_j >= 0.0
