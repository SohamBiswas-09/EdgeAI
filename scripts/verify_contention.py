"""Month 2, Step 2: Controlled GPU/CPU Contention Harness Verification.

Runs yolo11s under low, medium, and high contention profiles while logging live NVML
GPU utilization, power draw, CPU utilization, and synchronized inference latency.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import numpy as np
import torch
from ultralytics import YOLO

from adaptive_edge.contention import ContentionHarness
from adaptive_edge.monitors import AsyncResourceMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify contention profiles with live NVML.")
    parser.add_argument("--weights", type=str, default="yolo11s.pt")
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument(
        "--out", type=Path, default=Path("results/month2_contention_verification.json")
    )
    args = parser.parse_args()

    device = "cuda:0"
    model = YOLO(args.weights)
    model.to(device)
    model.model.half()

    rng = np.random.default_rng(42)
    sample_img = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    for _ in range(20):
        _ = model.predict(sample_img, imgsz=640, device=device, quantize="fp16", verbose=False)
    torch.cuda.synchronize()

    profiles = ["low", "medium", "high"]
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.weights,
        "iters": args.iters,
        "profiles": [],
    }

    with AsyncResourceMonitor(gpu_index=0, poll_hz=20.0) as mon:
        for idx, prof in enumerate(profiles):
            print(f"\n[{idx + 1}/{len(profiles)}] Verifying contention profile='{prof}'...")
            latencies_ms: list[float] = []
            with ContentionHarness(prof, device=device):
                time.sleep(0.5)  # Let contention threads stabilize
                mon.start_window()
                for _ in range(args.iters):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = model.predict(
                        sample_img, imgsz=640, device=device, quantize="fp16", verbose=False
                    )
                    torch.cuda.synchronize()
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                telemetry = mon.stop_window()

            lat_arr = np.asarray(latencies_ms, dtype=np.float64)
            entry = {
                "profile": prof,
                "latency_ms": {
                    "mean": round(float(np.mean(lat_arr)), 3),
                    "p50": round(float(np.percentile(lat_arr, 50)), 3),
                    "p95": round(float(np.percentile(lat_arr, 95)), 3),
                },
                "telemetry": telemetry.to_dict(),
            }
            report["profiles"].append(entry)
            print(
                f"  -> lat_mean={entry['latency_ms']['mean']:.2f} ms | "
                f"P95={entry['latency_ms']['p95']:.2f} ms | "
                f"GPU_util={telemetry.gpu_util_mean_pct:.1f}% | "
                f"CPU_util={telemetry.cpu_util_mean_pct:.1f}% | "
                f"GPU_power={telemetry.gpu_power_mean_w:.2f} W"
            )
            if idx < len(profiles) - 1:
                time.sleep(3.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved contention verification -> {args.out}")


if __name__ == "__main__":
    main()
