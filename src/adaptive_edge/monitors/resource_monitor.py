"""Asynchronous NVML + psutil resource monitor and sustained GPU energy integrator.

Polling nvidia-smi via subprocess adds 30-100 ms of latency per call and would distort
single-frame inference benchmarks. This monitor polls NVML and psutil in a dedicated
background thread and exposes a cached snapshot to the inference thread in <0.05 ms.

Caveat: NVML reports GPU board power only (not CPU/RAM/display) at ~10-100 ms hardware
update intervals. Energy per frame must be computed over sustained multi-frame bursts
via trapezoidal integration, never from single-frame instantaneous readings.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import psutil

try:
    import pynvml

    _HAS_NVML = True
except ImportError:
    pynvml = None  # type: ignore[assignment]
    _HAS_NVML = False


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time hardware telemetry snapshot."""

    timestamp_s: float
    cpu_util_pct: float
    ram_used_mb: float
    ram_available_mb: float
    gpu_available: bool
    gpu_util_pct: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    gpu_power_w: float | None = None
    gpu_power_limit_w: float | None = None
    gpu_temp_c: float | None = None
    gpu_clock_mhz: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowTelemetrySummary:
    """Aggregated telemetry and integrated GPU energy over a benchmark window."""

    duration_s: float
    num_samples: int
    cpu_util_mean_pct: float
    cpu_util_peak_pct: float
    gpu_util_mean_pct: float | None
    gpu_util_peak_pct: float | None
    vram_used_peak_mb: float | None
    gpu_power_mean_w: float | None
    gpu_power_peak_w: float | None
    gpu_energy_total_j: float | None
    gpu_temp_start_c: float | None
    gpu_temp_end_c: float | None
    gpu_temp_peak_c: float | None
    gpu_clock_mean_mhz: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def integrate_energy_joules(timestamps_s: list[float], powers_w: list[float]) -> float | None:
    """Integrate power (Watts) over time (seconds) via the trapezoidal rule."""
    if len(timestamps_s) < 2 or len(timestamps_s) != len(powers_w):
        return None
    t = np.asarray(timestamps_s, dtype=np.float64)
    p = np.asarray(powers_w, dtype=np.float64)
    if np.any(np.diff(t) < 0):
        raise ValueError("Timestamps must be monotonically non-decreasing.")
    return float(np.trapezoid(p, t))


class AsyncResourceMonitor:
    """Background daemon thread polling CPU, RAM, and NVML GPU telemetry."""

    def __init__(self, gpu_index: int = 0, poll_hz: float = 20.0) -> None:
        if poll_hz <= 0:
            raise ValueError("poll_hz must be positive.")
        self.gpu_index = gpu_index
        self.poll_interval_s = 1.0 / poll_hz

        self._nvml_initialized = False
        self._gpu_handle: Any = None
        self._gpu_name: str | None = None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: ResourceSnapshot | None = None
        self._recording = False
        self._window_start_s: float = 0.0
        self._recorded: list[ResourceSnapshot] = []

    @property
    def gpu_name(self) -> str | None:
        return self._gpu_name

    def _init_nvml(self) -> None:
        if not _HAS_NVML or pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            name = pynvml.nvmlDeviceGetName(self._gpu_handle)
            self._gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            self._nvml_initialized = True
        except Exception:
            self._nvml_initialized = False
            self._gpu_handle = None

    def _shutdown_nvml(self) -> None:
        if self._nvml_initialized and pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        self._nvml_initialized = False
        self._gpu_handle = None

    def _sample_once(self) -> ResourceSnapshot:
        now = time.perf_counter()
        cpu_util = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_used_mb = float(vm.used) / (1024.0 * 1024.0)
        ram_avail_mb = float(vm.available) / (1024.0 * 1024.0)

        if not self._nvml_initialized or self._gpu_handle is None or pynvml is None:
            return ResourceSnapshot(
                timestamp_s=now,
                cpu_util_pct=cpu_util,
                ram_used_mb=ram_used_mb,
                ram_available_mb=ram_avail_mb,
                gpu_available=False,
            )

        gpu_util: float | None = None
        vram_used: float | None = None
        vram_total: float | None = None
        vram_free: float | None = None
        power_w: float | None = None
        power_limit_w: float | None = None
        temp_c: float | None = None
        clock_mhz: float | None = None

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
            gpu_util = float(util.gpu)
        except Exception:
            pass

        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
            vram_used = float(mem.used) / (1024.0 * 1024.0)
            vram_total = float(mem.total) / (1024.0 * 1024.0)
            vram_free = float(mem.free) / (1024.0 * 1024.0)
        except Exception:
            pass

        try:
            power_w = float(pynvml.nvmlDeviceGetPowerUsage(self._gpu_handle)) / 1000.0
        except Exception:
            pass

        try:
            power_limit_w = (
                float(pynvml.nvmlDeviceGetEnforcedPowerLimit(self._gpu_handle)) / 1000.0
            )
        except Exception:
            pass

        try:
            temp_c = float(
                pynvml.nvmlDeviceGetTemperature(
                    self._gpu_handle, pynvml.NVML_TEMPERATURE_GPU
                )
            )
        except Exception:
            pass

        try:
            clock_mhz = float(
                pynvml.nvmlDeviceGetClockInfo(
                    self._gpu_handle, pynvml.NVML_CLOCK_GRAPHICS
                )
            )
        except Exception:
            pass

        return ResourceSnapshot(
            timestamp_s=now,
            cpu_util_pct=cpu_util,
            ram_used_mb=ram_used_mb,
            ram_available_mb=ram_avail_mb,
            gpu_available=True,
            gpu_util_pct=gpu_util,
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
            vram_free_mb=vram_free,
            gpu_power_w=power_w,
            gpu_power_limit_w=power_limit_w,
            gpu_temp_c=temp_c,
            gpu_clock_mhz=clock_mhz,
        )

    def _run_loop(self) -> None:
        # Prime psutil cpu_percent baseline
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            snap = self._sample_once()
            with self._lock:
                self._latest = snap
                if self._recording and snap.timestamp_s >= self._window_start_s:
                    self._recorded.append(snap)
            self._stop_event.wait(self.poll_interval_s)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._init_nvml()
        self._stop_event.clear()
        # Capture one synchronous initial sample so get_latest() is never None.
        initial = self._sample_once()
        with self._lock:
            self._latest = initial
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._shutdown_nvml()

    def __enter__(self) -> AsyncResourceMonitor:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def get_latest(self) -> ResourceSnapshot:
        with self._lock:
            if self._latest is None:
                raise RuntimeError("Monitor has not been started.")
            return self._latest

    def start_window(self) -> None:
        snap = self._sample_once()
        with self._lock:
            self._window_start_s = snap.timestamp_s
            self._recorded = [snap]
            self._recording = True

    def stop_window(self) -> WindowTelemetrySummary:
        end_snap = self._sample_once()
        with self._lock:
            self._recording = False
            samples = [
                s for s in self._recorded if s.timestamp_s >= self._window_start_s
            ]
            samples.append(end_snap)
            self._recorded = []
        samples.sort(key=lambda s: s.timestamp_s)

        duration_s = max(0.0, samples[-1].timestamp_s - samples[0].timestamp_s)
        cpu_vals = [s.cpu_util_pct for s in samples]
        gpu_utils = [s.gpu_util_pct for s in samples if s.gpu_util_pct is not None]
        vram_used = [s.vram_used_mb for s in samples if s.vram_used_mb is not None]
        power_pairs = [
            (s.timestamp_s, s.gpu_power_w) for s in samples if s.gpu_power_w is not None
        ]
        temps = [s.gpu_temp_c for s in samples if s.gpu_temp_c is not None]
        clocks = [s.gpu_clock_mhz for s in samples if s.gpu_clock_mhz is not None]

        energy_j: float | None = None
        power_mean: float | None = None
        power_peak: float | None = None
        if power_pairs:
            ts = [p[0] for p in power_pairs]
            pw = [p[1] for p in power_pairs]
            power_mean = float(np.mean(pw))
            power_peak = float(np.max(pw))
            energy_j = integrate_energy_joules(ts, pw)

        return WindowTelemetrySummary(
            duration_s=duration_s,
            num_samples=len(samples),
            cpu_util_mean_pct=float(np.mean(cpu_vals)),
            cpu_util_peak_pct=float(np.max(cpu_vals)),
            gpu_util_mean_pct=float(np.mean(gpu_utils)) if gpu_utils else None,
            gpu_util_peak_pct=float(np.max(gpu_utils)) if gpu_utils else None,
            vram_used_peak_mb=float(np.max(vram_used)) if vram_used else None,
            gpu_power_mean_w=power_mean,
            gpu_power_peak_w=power_peak,
            gpu_energy_total_j=energy_j,
            gpu_temp_start_c=temps[0] if temps else None,
            gpu_temp_end_c=temps[-1] if temps else None,
            gpu_temp_peak_c=float(np.max(temps)) if temps else None,
            gpu_clock_mean_mhz=float(np.mean(clocks)) if clocks else None,
        )
