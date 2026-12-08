"""Month 1, Step 1: Hardware, CUDA, and NVML Telemetry Sanity Checker.

Verifies PyTorch CUDA availability, exact GPU specs, NVML power/thermal polling,
and lock-free snapshot read latency, saving a reproducible hardware manifest JSON.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import numpy as np
import psutil
import torch
import ultralytics

from adaptive_edge.monitors import AsyncResourceMonitor


def main() -> None:
    cuda_available = torch.cuda.is_available()
    manifest: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "ultralytics_version": ultralytics.__version__,
        "cuda_available": cuda_available,
    }

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        manifest["gpu_name"] = props.name
        manifest["gpu_vram_mb"] = round(props.total_memory / (1024**2), 1)
        manifest["gpu_sm_count"] = props.multi_processor_count
        manifest["gpu_compute_capability"] = f"{props.major}.{props.minor}"

    with AsyncResourceMonitor(gpu_index=0, poll_hz=20.0) as mon:
        time.sleep(0.3)
        read_times_ms: list[float] = []
        for _ in range(1000):
            t0 = time.perf_counter()
            snap = mon.get_latest()
            read_times_ms.append((time.perf_counter() - t0) * 1000.0)

        manifest["nvml_snapshot"] = snap.to_dict()
        manifest["monitor_read_overhead_ms"] = {
            "mean": round(float(np.mean(read_times_ms)), 5),
            "p95": round(float(np.percentile(read_times_ms, 95)), 5),
        }

    out_path = Path("results/hardware_manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== Hardware & Telemetry Sanity Check ===")
    print(json.dumps(manifest, indent=2))
    print(f"\nSaved manifest to {out_path}")


if __name__ == "__main__":
    main()
