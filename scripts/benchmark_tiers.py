"""Month 1, Step 2: Static Multi-Tier YOLO Benchmark & 3-Tier VRAM Residency Audit.

Measures synchronized per-frame latency (mean, std, P50, P95, P99, FPS), peak VRAM,
sustained GPU power (W), GPU energy per frame (J/frame), temperature, and clock speed
for each candidate tier individually, followed by a simultaneous 3-tier VRAM residency check.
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

# Keep Ultralytics settings self-contained inside the workspace for reproducibility.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from adaptive_edge.monitors import AsyncResourceMonitor


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_dummy_image(imgsz: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(imgsz, imgsz, 3), dtype=np.uint8)


def benchmark_single_tier(
    tier_key: str,
    tier_cfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    monitor: AsyncResourceMonitor,
) -> dict[str, Any]:
    device = str(exp_cfg["device"])
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested in config, but torch.cuda.is_available() is False.")

    imgsz = int(tier_cfg.get("imgsz", exp_cfg["imgsz"]))
    half = bool(exp_cfg["half"])
    warmup_iters = int(exp_cfg["warmup_iters"])
    bench_iters = int(exp_cfg["benchmark_iters"])
    seed = int(exp_cfg["seed"])

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    weights = str(tier_cfg["weights"])
    model = YOLO(weights)
    # Move underlying nn.Module to target device once so weight load is excluded from frame timing.
    model.to(device)
    if half and device.startswith("cuda"):
        model.model.half()

    quantize = "fp16" if (half and device.startswith("cuda")) else None
    sample_img = _make_dummy_image(imgsz, seed=seed)

    # Warm-up
    for _ in range(warmup_iters):
        _ = model.predict(
            sample_img, imgsz=imgsz, device=device, quantize=quantize, verbose=False
        )
    _sync(device)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    monitor.start_window()
    t_total_start = time.perf_counter()

    for _ in range(bench_iters):
        _sync(device)
        t0 = time.perf_counter()
        _ = model.predict(
            sample_img, imgsz=imgsz, device=device, quantize=quantize, verbose=False
        )
        _sync(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total_wall_s = time.perf_counter() - t_total_start
    telemetry = monitor.stop_window()

    # Pure GPU forward pass latency (isolates neural network compute from Python/NMS overhead)
    dtype = torch.float16 if (half and device.startswith("cuda")) else torch.float32
    x_gpu = torch.randn((1, 3, imgsz, imgsz), device=device, dtype=dtype)
    model.model.eval()
    with torch.inference_mode():
        for _ in range(20):
            _ = model.model(x_gpu)
        _sync(device)
        fwd_latencies_ms: list[float] = []
        for _ in range(100):
            _sync(device)
            t0 = time.perf_counter()
            _ = model.model(x_gpu)
            _sync(device)
            fwd_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    fwd_arr = np.asarray(fwd_latencies_ms, dtype=np.float64)

    peak_torch_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if device.startswith("cuda")
        else 0.0
    )
    allocated_torch_vram_mb = (
        round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        if device.startswith("cuda")
        else 0.0
    )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    energy_per_frame_j = (
        round(telemetry.gpu_energy_total_j / bench_iters, 5)
        if telemetry.gpu_energy_total_j is not None
        else None
    )

    # Clean up model before next isolated tier measurement
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "tier_key": tier_key,
        "model_name": tier_cfg["name"],
        "weights": weights,
        "role": tier_cfg["role"],
        "imgsz": imgsz,
        "half": half,
        "benchmark_iters": bench_iters,
        "total_wall_s": round(total_wall_s, 3),
        "fps": round(bench_iters / total_wall_s, 2),
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 3),
            "std": round(float(np.std(lat_arr)), 3),
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
        },
        "pure_forward_ms": {
            "mean": round(float(np.mean(fwd_arr)), 3),
            "p50": round(float(np.percentile(fwd_arr, 50)), 3),
            "p95": round(float(np.percentile(fwd_arr, 95)), 3),
        },
        "torch_vram_allocated_mb": allocated_torch_vram_mb,
        "torch_vram_peak_mb": peak_torch_vram_mb,
        "gpu_energy_per_frame_j": energy_per_frame_j,
        "telemetry": telemetry.to_dict(),
    }


def audit_multi_tier_vram_residency(
    tiers_cfg: dict[str, dict[str, Any]],
    exp_cfg: dict[str, Any],
    vram_budget_mb: float,
) -> dict[str, Any]:
    """Load all K tiers simultaneously into VRAM and execute one pass of each."""
    device = str(exp_cfg["device"])
    imgsz = int(exp_cfg["imgsz"])
    half = bool(exp_cfg["half"])
    sample_img = _make_dummy_image(imgsz, seed=int(exp_cfg["seed"]))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    loaded_models: dict[str, YOLO] = {}
    for tier_key, cfg in tiers_cfg.items():
        m = YOLO(str(cfg["weights"]))
        m.to(device)
        if half and device.startswith("cuda"):
            m.model.half()
        loaded_models[tier_key] = m

    after_load_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    quantize = "fp16" if (half and device.startswith("cuda")) else None
    for tier_key, m in loaded_models.items():
        tier_imgsz = int(tiers_cfg[tier_key].get("imgsz", imgsz))
        _ = m.predict(
            sample_img, imgsz=tier_imgsz, device=device, quantize=quantize, verbose=False
        )
    _sync(device)

    peak_all_resident_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    reserved_all_resident_mb = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)

    loaded_models.clear()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "num_resident_tiers": len(tiers_cfg),
        "weights_allocated_mb": round(after_load_mb, 2),
        "peak_allocated_mb": round(peak_all_resident_mb, 2),
        "peak_reserved_mb": round(reserved_all_resident_mb, 2),
        "vram_budget_mb": vram_budget_mb,
        "fits_in_budget": peak_all_resident_mb < (0.75 * vram_budget_mb),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark static YOLO tiers on local GPU.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiers.yaml"))
    parser.add_argument("--iters", type=int, default=None, help="Override benchmark_iters")
    parser.add_argument(
        "--out", type=Path, default=Path("results/month1_static_tier_benchmark.json")
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    if args.iters is not None:
        exp_cfg["benchmark_iters"] = args.iters
    tiers_cfg = cfg["tiers"]
    cooldown_s = float(exp_cfg.get("cooldown_seconds", 5.0))
    poll_hz = float(exp_cfg.get("nvml_poll_hz", 20.0))

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "experiment": exp_cfg,
        "tiers": [],
    }

    with AsyncResourceMonitor(gpu_index=0, poll_hz=poll_hz) as monitor:
        for idx, (tier_key, tier_cfg) in enumerate(tiers_cfg.items()):
            print(f"\n[{idx + 1}/{len(tiers_cfg)}] Benchmarking {tier_cfg['name']} ({tier_key})...")
            res = benchmark_single_tier(tier_key, tier_cfg, exp_cfg, monitor)
            results["tiers"].append(res)
            print(
                f"  -> mean={res['latency_ms']['mean']:.2f} ms | "
                f"P95={res['latency_ms']['p95']:.2f} ms | "
                f"FPS={res['fps']:.1f} | "
                f"Peak PyTorch VRAM={res['torch_vram_peak_mb']:.1f} MB | "
                f"GPU Energy/frame={res['gpu_energy_per_frame_j']} J"
            )
            if idx < len(tiers_cfg) - 1 and cooldown_s > 0:
                print(f"  Cooling down for {cooldown_s:.0f}s...")
                time.sleep(cooldown_s)

    if torch.cuda.is_available():
        print("\nAuditing simultaneous 3-tier VRAM residency...")
        residency = audit_multi_tier_vram_residency(
            tiers_cfg, exp_cfg, float(cfg.get("vram_budget_mb", 4096))
        )
        results["multi_tier_vram_residency"] = residency
        print(
            f"  -> All 3 tiers loaded: weights={residency['weights_allocated_mb']:.1f} MB, "
            f"peak_allocated={residency['peak_allocated_mb']:.1f} MB, "
            f"peak_reserved={residency['peak_reserved_mb']:.1f} MB "
            f"(fits_in_budget={residency['fits_in_budget']})"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {args.out}")


if __name__ == "__main__":
    main()
