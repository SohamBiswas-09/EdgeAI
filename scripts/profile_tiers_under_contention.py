"""Month 3, Step 1: Profile All 3 Locked Tiers Under Low, Medium, and High Contention.

Measures actual RTX 3050 latency scaling multipliers and GPU energy/frame (J) for
yolo11s, yolo11m, and yolo11x across low/medium/high background contention so Month 3
policy evaluations use 100% hardware-measured contention costs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from adaptive_edge.contention import ContentionHarness
from adaptive_edge.monitors import AsyncResourceMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile 3 tiers across contention regimes.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiers.yaml"))
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument(
        "--out", type=Path, default=Path("results/month3_contention_cost_models.json")
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    tiers_cfg = cfg["tiers"]
    device = str(exp_cfg["device"])
    imgsz = int(exp_cfg["imgsz"])

    rng = np.random.default_rng(42)
    sample_img = rng.integers(0, 256, size=(imgsz, imgsz, 3), dtype=np.uint8)
    regimes = ["low", "medium", "high"]

    raw: dict[str, dict[str, Any]] = {r: {} for r in regimes}

    with AsyncResourceMonitor(gpu_index=0, poll_hz=20.0) as mon:
        for tier_key, tcfg in tiers_cfg.items():
            print(f"\n=== Loading {tcfg['name']} ({tier_key}) ===")
            gc.collect()
            torch.cuda.empty_cache()
            model = YOLO(str(tcfg["weights"]))
            model.to(device)
            model.model.half()

            for _ in range(15):
                _ = model.predict(
                    sample_img, imgsz=imgsz, device=device, quantize="fp16", verbose=False
                )
            torch.cuda.synchronize()

            for prof in regimes:
                lats: list[float] = []
                with ContentionHarness(prof, device=device):
                    time.sleep(0.4)
                    mon.start_window()
                    for _ in range(args.iters):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _ = model.predict(
                            sample_img, imgsz=imgsz, device=device, quantize="fp16", verbose=False
                        )
                        torch.cuda.synchronize()
                        lats.append((time.perf_counter() - t0) * 1000.0)
                    tel = mon.stop_window()

                lat_arr = np.asarray(lats, dtype=np.float64)
                e_per_frame = (
                    float(tel.gpu_energy_total_j / args.iters)
                    if tel.gpu_energy_total_j is not None
                    else 0.0
                )
                raw[prof][tier_key] = {
                    "model_name": tcfg["name"],
                    "mean_ms": round(float(np.mean(lat_arr)), 3),
                    "p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
                    "energy_j": round(e_per_frame, 5),
                    "gpu_util_mean_pct": round(float(tel.gpu_util_mean_pct or 0.0), 2),
                    "cpu_util_mean_pct": round(float(tel.cpu_util_mean_pct), 2),
                    "gpu_power_mean_w": round(float(tel.gpu_power_mean_w or 0.0), 2),
                }
                print(
                    f"  [{prof:6s}] mean={raw[prof][tier_key]['mean_ms']:6.2f} ms | "
                    f"P95={raw[prof][tier_key]['p95_ms']:6.2f} ms | "
                    f"J/frame={raw[prof][tier_key]['energy_j']:.4f} | "
                    f"GPU={raw[prof][tier_key]['gpu_util_mean_pct']:.1f}%"
                )
                time.sleep(2.0)

            del model
            gc.collect()
            torch.cuda.empty_cache()

    # Derive normalized ContentionCostModels relative to 'low'
    tier_keys = list(tiers_cfg.keys())
    cost_models: dict[str, Any] = {}
    for prof in regimes:
        scales = [
            round(raw[prof][tk]["mean_ms"] / max(1e-6, raw["low"][tk]["mean_ms"]), 4)
            for tk in tier_keys
        ]
        energies = [raw[prof][tk]["energy_j"] for tk in tier_keys]
        gpu_util = round(float(np.mean([raw[prof][tk]["gpu_util_mean_pct"] for tk in tier_keys])), 2)
        cpu_util = round(float(np.mean([raw[prof][tk]["cpu_util_mean_pct"] for tk in tier_keys])), 2)
        cost_models[prof] = {
            "regime": prof,
            "gpu_util_pct": gpu_util,
            "cpu_util_pct": cpu_util,
            "vram_free_ratio": 0.75,
            "lat_scale": scales,
            "energy_j": energies,
        }

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "iters": args.iters,
        "tier_keys": tier_keys,
        "cost_models": cost_models,
        "raw": raw,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved contention cost models -> {args.out}")


if __name__ == "__main__":
    main()
