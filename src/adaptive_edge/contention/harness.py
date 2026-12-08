"""Reproducible GPU and CPU background contention harness.

Emulates co-located edge workloads (low, medium, high, dynamic_burst) on a laptop GPU
using tiny-VRAM (~12 MB) duty-cycled FP16 CUDA matrix multiplications and optional
CPU busy-wait loops so 4 GB VRAM remains available for the 3-tier YOLO detector bank.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ContentionProfile:
    """Parameters defining a reproducible background contention regime."""

    name: str
    gpu_duty_cycle: float       # Fraction of each period spent running GPU kernels [0, 1]
    gpu_matmul_size: int        # Square FP16 matrix dimension (1024 -> ~2 MB/tensor)
    gpu_ops_per_burst: int      # Consecutive matmuls per active burst
    cpu_workers: int            # Number of background CPU load threads
    cpu_duty_cycle: float       # Fraction of each 50 ms period spent busy on CPU
    dynamic_period_s: float = 0.0  # If > 0, modulates duty cycle between low and high


CONTENTION_PROFILES: dict[str, ContentionProfile] = {
    "low": ContentionProfile(
        name="low",
        gpu_duty_cycle=0.0,
        gpu_matmul_size=0,
        gpu_ops_per_burst=0,
        cpu_workers=0,
        cpu_duty_cycle=0.0,
    ),
    "medium": ContentionProfile(
        name="medium",
        gpu_duty_cycle=0.45,
        gpu_matmul_size=1536,
        gpu_ops_per_burst=4,
        cpu_workers=2,
        cpu_duty_cycle=0.40,
    ),
    "high": ContentionProfile(
        name="high",
        gpu_duty_cycle=0.85,
        gpu_matmul_size=2048,
        gpu_ops_per_burst=8,
        cpu_workers=4,
        cpu_duty_cycle=0.75,
    ),
    "dynamic_burst": ContentionProfile(
        name="dynamic_burst",
        gpu_duty_cycle=0.80,
        gpu_matmul_size=2048,
        gpu_ops_per_burst=6,
        cpu_workers=2,
        cpu_duty_cycle=0.60,
        dynamic_period_s=6.0,
    ),
}


class ContentionHarness:
    """Context-managed background GPU/CPU contention generator."""

    def __init__(self, profile: str | ContentionProfile = "low", device: str = "cuda:0") -> None:
        if isinstance(profile, str):
            if profile not in CONTENTION_PROFILES:
                raise ValueError(
                    f"Unknown contention profile '{profile}'. "
                    f"Choose from {sorted(CONTENTION_PROFILES.keys())}."
                )
            self.profile = CONTENTION_PROFILES[profile]
        else:
            self.profile = profile

        self.device = device
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._start_time: float = 0.0

    def _effective_scale(self) -> float:
        if self.profile.dynamic_period_s <= 0.0:
            return 1.0
        elapsed = time.perf_counter() - self._start_time
        # Alternating step/wave: 0.15 (quiet) to 1.0 (heavy burst)
        phase = (elapsed % self.profile.dynamic_period_s) / self.profile.dynamic_period_s
        return 1.0 if phase >= 0.5 else 0.10

    def _gpu_worker(self) -> None:
        if not torch.cuda.is_available() or self.profile.gpu_duty_cycle <= 0.0:
            return

        n = self.profile.gpu_matmul_size
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream):
            a = torch.randn((n, n), device=self.device, dtype=torch.float16)
            b = torch.randn((n, n), device=self.device, dtype=torch.float16)

        try:
            while not self._stop_event.is_set():
                duty = min(0.95, max(0.0, self.profile.gpu_duty_cycle * self._effective_scale()))
                if duty <= 0.02:
                    self._stop_event.wait(0.05)
                    continue

                t0 = time.perf_counter()
                with torch.cuda.stream(stream), torch.inference_mode():
                    for _ in range(self.profile.gpu_ops_per_burst):
                        _ = torch.matmul(a, b)
                stream.synchronize()
                busy_s = time.perf_counter() - t0

                sleep_s = busy_s * (1.0 - duty) / max(duty, 1e-3)
                if sleep_s > 0.001:
                    self._stop_event.wait(min(sleep_s, 0.2))
        finally:
            del a, b
            torch.cuda.empty_cache()

    def _cpu_worker(self) -> None:
        rng = np.random.default_rng(12345)
        vec = rng.random(4096, dtype=np.float64)
        period_s = 0.05
        while not self._stop_event.is_set():
            duty = min(0.95, max(0.0, self.profile.cpu_duty_cycle * self._effective_scale()))
            busy_target = period_s * duty
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < busy_target and not self._stop_event.is_set():
                _ = float(np.dot(vec, vec)) + math.sin(t0)
            rem = period_s - (time.perf_counter() - t0)
            if rem > 0.001:
                self._stop_event.wait(rem)

    def start(self) -> None:
        if self._threads:
            return
        self._stop_event.clear()
        self._start_time = time.perf_counter()

        if self.profile.gpu_duty_cycle > 0.0 and torch.cuda.is_available():
            t = threading.Thread(target=self._gpu_worker, name="gpu-contention", daemon=True)
            t.start()
            self._threads.append(t)

        for idx in range(self.profile.cpu_workers):
            t = threading.Thread(
                target=self._cpu_worker, name=f"cpu-contention-{idx}", daemon=True
            )
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()

    def __enter__(self) -> ContentionHarness:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
