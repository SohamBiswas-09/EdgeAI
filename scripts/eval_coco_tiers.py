"""Month 1, Step 3: COCO val2017 Static Tier Accuracy, Latency & Energy Evaluator.

Evaluates all candidate tiers in configs/tiers.yaml on COCO val2017 (or a deterministic
subset via --max-images), producing:
  1. Official pycocotools dataset metrics (mAP@50:95, mAP@50, mAP@75, AP_s/m/l, AR@100)
  2. Synchronized latency percentiles (mean, P50, P95, P99, FPS) and GPU energy/frame (J)
  3. Per-image quality Q_k(i), latency L_k(i), and post-inference confidence stats saved
     to CSV for Month 2 complexity correlation and Month 3 Oracle/Supervised routing.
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

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm
from ultralytics import YOLO

from adaptive_edge.evaluation.coco_metrics import COCO80_TO_COCO91, compute_frame_quality
from adaptive_edge.monitors import AsyncResourceMonitor


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _load_gt_for_image(coco_gt: COCO, img_id: int) -> tuple[np.ndarray, np.ndarray]:
    ann_ids = coco_gt.getAnnIds(imgIds=[img_id], iscrowd=False)
    anns = coco_gt.loadAnns(ann_ids)
    if not anns:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    boxes = []
    cats = []
    for a in anns:
        x, y, w, h = a["bbox"]
        boxes.append([x, y, x + w, y + h])
        cats.append(int(a["category_id"]))
    return np.asarray(boxes, dtype=np.float64), np.asarray(cats, dtype=np.int64)


def evaluate_tier_on_coco(
    tier_key: str,
    tier_cfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    coco_gt: COCO,
    img_ids: list[int],
    val_dir: Path,
    monitor: AsyncResourceMonitor,
    conf_eval_threshold: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    device = str(exp_cfg["device"])
    imgsz = int(tier_cfg.get("imgsz", exp_cfg["imgsz"]))
    half = bool(exp_cfg["half"])
    quantize = "fp16" if (half and device.startswith("cuda")) else None

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = YOLO(str(tier_cfg["weights"]))
    model.to(device)
    if half and device.startswith("cuda"):
        model.model.half()

    # Warm-up on first image
    first_info = coco_gt.loadImgs([img_ids[0]])[0]
    first_img = cv2.imread(str(val_dir / first_info["file_name"]))
    for _ in range(20):
        _ = model.predict(
            first_img, imgsz=imgsz, device=device, quantize=quantize, conf=0.001, verbose=False
        )
    _sync(device)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    coco_predictions: list[dict[str, Any]] = []
    per_frame_rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    monitor.start_window()
    t_wall_start = time.perf_counter()

    for img_id in tqdm(img_ids, desc=f"{tier_cfg['name']}", leave=False):
        img_info = coco_gt.loadImgs([img_id])[0]
        img_path = val_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        _sync(device)
        t0 = time.perf_counter()
        res = model.predict(
            img,
            imgsz=imgsz,
            device=device,
            quantize=quantize,
            conf=0.001,
            iou=0.7,
            max_det=300,
            verbose=False,
        )[0]
        _sync(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float64)
            confs = boxes.conf.detach().cpu().numpy().astype(np.float64)
            cls80 = boxes.cls.detach().cpu().numpy().astype(np.int64)
            cat91 = np.asarray([COCO80_TO_COCO91[c] for c in cls80], dtype=np.int64)

            for b, c91, s in zip(xyxy, cat91, confs, strict=True):
                coco_predictions.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(c91),
                        "bbox": [
                            round(float(b[0]), 2),
                            round(float(b[1]), 2),
                            round(float(b[2] - b[0]), 2),
                            round(float(b[3] - b[1]), 2),
                        ],
                        "score": round(float(s), 5),
                    }
                )
        else:
            xyxy = np.zeros((0, 4), dtype=np.float64)
            confs = np.zeros((0,), dtype=np.float64)
            cat91 = np.zeros((0,), dtype=np.int64)

        gt_boxes, gt_cats = _load_gt_for_image(coco_gt, img_id)
        fq = compute_frame_quality(
            gt_boxes,
            gt_cats,
            xyxy,
            cat91,
            confs,
            conf_threshold=conf_eval_threshold,
            iou_threshold=0.50,
        )

        row = {
            "image_id": int(img_id),
            "file_name": img_info["file_name"],
            "width": int(img_info["width"]),
            "height": int(img_info["height"]),
            "tier_key": tier_key,
            "model_name": tier_cfg["name"],
            "latency_ms": round(lat_ms, 4),
            **fq.to_dict(),
        }
        per_frame_rows.append(row)

    total_wall_s = time.perf_counter() - t_wall_start
    telemetry = monitor.stop_window()

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if device.startswith("cuda")
        else 0.0
    )

    # Official COCOeval over the exact evaluated img_ids
    if coco_predictions:
        coco_dt = coco_gt.loadRes(coco_predictions)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.imgIds = img_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        stats = coco_eval.stats
        coco_metrics = {
            "mAP_50_95": round(float(stats[0]), 5),
            "mAP_50": round(float(stats[1]), 5),
            "mAP_75": round(float(stats[2]), 5),
            "AP_small": round(float(stats[3]), 5),
            "AP_medium": round(float(stats[4]), 5),
            "AP_large": round(float(stats[5]), 5),
            "AR_100": round(float(stats[8]), 5),
        }
    else:
        coco_metrics = {
            "mAP_50_95": 0.0,
            "mAP_50": 0.0,
            "mAP_75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "AR_100": 0.0,
        }

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    f1_arr = np.asarray([r["f1_50"] for r in per_frame_rows], dtype=np.float64)
    prec_arr = np.asarray([r["precision"] for r in per_frame_rows], dtype=np.float64)
    rec_arr = np.asarray([r["recall"] for r in per_frame_rows], dtype=np.float64)
    energy_per_frame_j = (
        round(telemetry.gpu_energy_total_j / len(img_ids), 5)
        if telemetry.gpu_energy_total_j is not None
        else None
    )

    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    summary = {
        "tier_key": tier_key,
        "model_name": tier_cfg["name"],
        "num_images": len(img_ids),
        "coco_metrics": coco_metrics,
        "mean_frame_f1_50": round(float(np.mean(f1_arr)), 5),
        "mean_frame_precision": round(float(np.mean(prec_arr)), 5),
        "mean_frame_recall": round(float(np.mean(rec_arr)), 5),
        "total_wall_s": round(total_wall_s, 3),
        "fps_infer_only": round(1000.0 / float(np.mean(lat_arr)), 2),
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 3),
            "std": round(float(np.std(lat_arr)), 3),
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
        },
        "torch_vram_peak_mb": peak_vram_mb,
        "gpu_energy_per_frame_j": energy_per_frame_j,
        "telemetry": telemetry.to_dict(),
    }
    return summary, per_frame_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate static YOLO tiers on COCO val2017.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiers.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/coco"))
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional deterministic subset size (default: all 5,000 val2017 images)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-summary", type=Path, default=Path("results/month1_coco_tier_summary.json")
    )
    parser.add_argument(
        "--out-per-frame", type=Path, default=Path("results/month1_coco_per_frame_tiers.csv")
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    tiers_cfg = cfg["tiers"]
    cooldown_s = float(exp_cfg.get("cooldown_seconds", 5.0))
    poll_hz = float(exp_cfg.get("nvml_poll_hz", 20.0))

    ann_file = args.data_dir / "annotations" / "instances_val2017.json"
    val_dir = args.data_dir / "val2017"
    if not ann_file.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"COCO val2017 not found under {args.data_dir}. Run scripts/download_coco_val.py first."
        )

    coco_gt = COCO(str(ann_file))
    all_img_ids = sorted(coco_gt.getImgIds())
    if args.max_images is not None and args.max_images < len(all_img_ids):
        rng = np.random.default_rng(args.seed)
        img_ids = sorted(rng.choice(all_img_ids, size=args.max_images, replace=False).tolist())
    else:
        img_ids = all_img_ids

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(args.config),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "num_images": len(img_ids),
        "seed": args.seed,
        "tiers": [],
    }
    all_rows: list[dict[str, Any]] = []

    with AsyncResourceMonitor(gpu_index=0, poll_hz=poll_hz) as monitor:
        for idx, (tier_key, tier_cfg) in enumerate(tiers_cfg.items()):
            print(f"\n[{idx + 1}/{len(tiers_cfg)}] Evaluating {tier_cfg['name']} on {len(img_ids)} COCO images...")
            summary, rows = evaluate_tier_on_coco(
                tier_key, tier_cfg, exp_cfg, coco_gt, img_ids, val_dir, monitor
            )
            report["tiers"].append(summary)
            all_rows.extend(rows)
            cm = summary["coco_metrics"]
            print(
                f"  -> mAP@50:95={cm['mAP_50_95']:.4f} | mAP@50={cm['mAP_50']:.4f} | "
                f"mean_lat={summary['latency_ms']['mean']:.2f} ms | "
                f"P95={summary['latency_ms']['p95']:.2f} ms | "
                f"J/frame={summary['gpu_energy_per_frame_j']}"
            )
            if idx < len(tiers_cfg) - 1 and cooldown_s > 0:
                time.sleep(cooldown_s)

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(report, indent=2), encoding="utf-8")

    df = pd.DataFrame(all_rows)
    args.out_per_frame.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_per_frame, index=False)
    print(f"\nSaved summary -> {args.out_summary}")
    print(f"Saved per-frame metrics ({len(df)} rows) -> {args.out_per_frame}")


if __name__ == "__main__":
    main()
