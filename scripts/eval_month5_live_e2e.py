"""Month 5: Live End-to-End GPU Validation & Unseen Visual Domain-Shift Benchmark.

Executes the actual VRAM-resident 3-tier MultiTierInferenceEngine (yolo11s/m/x) on
strictly held-out COCO val2017 images under:
  A) Live low and live high GPU/CPU contention (ContentionHarness)
  B) Zero-shot unseen visual domain shifts (clean, low_light, motion_blur, fog_haze)

Measures exact live pycocotools mAP@50:95, mAP@50, Frame F1@50, end-to-end latency
(pre-analysis + decision + GPU inference), live NVML GPU energy/frame, and peak VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from adaptive_edge.analyzers import ComplexityFeatures
from adaptive_edge.contention import ContentionHarness
from adaptive_edge.evaluation.coco_metrics import compute_frame_quality
from adaptive_edge.evaluation.perturbations import PERTURBATIONS, apply_perturbation
from adaptive_edge.inference import MultiTierInferenceEngine
from adaptive_edge.monitors import ResourceSnapshot
from adaptive_edge.policies import (
    ContentionCostModel,
    LinUCBPolicy,
    RuleBasedJointPolicy,
    SupervisedPreRouter,
    UtilityConfig,
    compute_utility,
    extract_bandit_context,
)


def _load_gt_for_image(coco_gt: COCO, img_id: int) -> tuple[np.ndarray, np.ndarray]:
    ann_ids = coco_gt.getAnnIds(imgIds=[img_id], iscrowd=False)
    anns = coco_gt.loadAnns(ann_ids)
    if not anns:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
    cats = [int(a["category_id"]) for a in anns]
    return np.asarray(boxes, dtype=np.float64), np.asarray(cats, dtype=np.int64)


def _run_coco_eval(coco_gt: COCO, img_ids: list[int], preds: list[dict[str, Any]]) -> dict[str, float]:
    if not preds:
        return {"mAP_50_95": 0.0, "mAP_50": 0.0, "AP_small": 0.0, "AP_large": 0.0}
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "mAP_50_95": round(float(ev.stats[0]), 5),
        "mAP_50": round(float(ev.stats[1]), 5),
        "AP_small": round(float(ev.stats[3]), 5),
        "AP_large": round(float(ev.stats[5]), 5),
    }


def run_live_policy(
    engine: MultiTierInferenceEngine,
    coco_gt: COCO,
    images_cache: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    selector: Callable[[ComplexityFeatures | None, ResourceSnapshot], int],
    run_pre_analyzer: bool,
    contention_profile: str,
    post_frame_hook: Callable[[int, float, float, ComplexityFeatures | None, ResourceSnapshot], None] | None = None,
) -> dict[str, Any]:
    preds: list[dict[str, Any]] = []
    f1s: list[float] = []
    total_lats: list[float] = []
    extract_lats: list[float] = []
    decide_lats: list[float] = []
    infer_lats: list[float] = []
    tier_counts = [0, 0, 0]
    img_ids = [item[0] for item in images_cache]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with ContentionHarness(contention_profile, device=engine.device):
        time.sleep(0.4)
        engine.monitor.start_window()
        for img_id, img_bgr, gt_boxes, gt_cats in images_cache:
            res = engine.infer_frame(
                img_bgr,
                selector=selector,
                run_pre_analyzer=run_pre_analyzer,
                is_video_stream=False,
                conf=0.001,
            )
            tier_counts[res.tier_used] += 1
            total_lats.append(res.total_ms)
            extract_lats.append(res.extract_ms)
            decide_lats.append(res.decide_ms)
            infer_lats.append(res.infer_ms)

            for b, c91, s in zip(res.xyxy, res.cat91, res.confs, strict=True):
                preds.append(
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

            fq = compute_frame_quality(gt_boxes, gt_cats, res.xyxy, res.cat91, res.confs)
            f1s.append(fq.f1_50)

            if post_frame_hook is not None:
                post_frame_hook(res.tier_used, fq.f1_50, res.total_ms, res.features, res.snapshot)

        telemetry = engine.monitor.stop_window()

    coco_m = _run_coco_eval(coco_gt, img_ids, preds)
    lat_arr = np.asarray(total_lats, dtype=np.float64)
    n = len(images_cache)
    energy_j = (
        round(telemetry.gpu_energy_total_j / n, 5)
        if telemetry.gpu_energy_total_j is not None
        else None
    )
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "num_images": n,
        "contention": contention_profile,
        "coco_metrics": coco_m,
        "mean_frame_f1": round(float(np.mean(f1s)), 4),
        "total_lat_mean_ms": round(float(np.mean(lat_arr)), 2),
        "total_lat_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "fps_e2e": round(1000.0 / float(np.mean(lat_arr)), 2),
        "extract_mean_ms": round(float(np.mean(extract_lats)), 3),
        "decide_mean_ms": round(float(np.mean(decide_lats)), 4),
        "infer_mean_ms": round(float(np.mean(infer_lats)), 2),
        "gpu_energy_per_frame_j": energy_j,
        "gpu_util_mean_pct": round(float(telemetry.gpu_util_mean_pct or 0.0), 1),
        "peak_torch_vram_mb": peak_vram_mb,
        "tier_pct": [round(100.0 * c / n, 1) for c in tier_counts],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Month 5 live end-to-end GPU benchmarks.")
    parser.add_argument("--dataset-csv", type=Path, default=Path("results/month2_coco500_dataset.csv"))
    parser.add_argument("--cost-models", type=Path, default=Path("results/month3_contention_cost_models.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/coco"))
    parser.add_argument("--eval-images", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-e2e", type=Path, default=Path("results/month5_live_e2e_summary.json"))
    parser.add_argument("--out-shift", type=Path, default=Path("results/month5_domain_shift_summary.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.dataset_csv)
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n_train = len(df) - args.eval_images
    train_df = df.iloc[idx[:n_train]].reset_index(drop=True)
    test_df = df.iloc[idx[n_train:]].reset_index(drop=True)

    # Fit E4_Supervised_PreRoute strictly on the disjoint training split (clean COCO only)
    e4_router = SupervisedPreRouter(seed=args.seed).fit(train_df)
    e3_rule = RuleBasedJointPolicy()
    ucfg = UtilityConfig(
        alpha=0.70, beta=0.18, gamma=0.12, latency_slo_ms=105.0, energy_ref_j=1.72, slo_penalty_lambda=0.35
    )

    cost_data = json.loads(args.cost_models.read_text(encoding="utf-8"))["cost_models"]
    cost_models = {
        k: ContentionCostModel(
            regime=v["regime"],
            gpu_util_pct=float(v["gpu_util_pct"]),
            cpu_util_pct=float(v["cpu_util_pct"]),
            vram_free_ratio=float(v["vram_free_ratio"]),
            lat_scale=tuple(float(x) for x in v["lat_scale"]),  # type: ignore[arg-type]
            energy_j=tuple(float(x) for x in v["energy_j"]),  # type: ignore[arg-type]
        )
        for k, v in cost_data.items()
    }

    ann_file = args.data_dir / "annotations" / "instances_val2017.json"
    val_dir = args.data_dir / "val2017"
    coco_gt = COCO(str(ann_file))

    # Pre-load held-out images into RAM so disk I/O does not confound GPU latency
    clean_cache: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for _, r in test_df.iterrows():
        img_id = int(r["image_id"])
        img = cv2.imread(str(val_dir / str(r["file_name"])))
        if img is None:
            raise FileNotFoundError(f"Missing {r['file_name']}")
        gt_b, gt_c = _load_gt_for_image(coco_gt, img_id)
        clean_cache.append((img_id, img, gt_b, gt_c))

    def _live_cost_from_snap(snap: ResourceSnapshot) -> ContentionCostModel:
        gpu_u = float(snap.gpu_util_pct or 40.0)
        if gpu_u >= 75.0:
            base = cost_models["high"]
        elif gpu_u >= 55.0:
            base = cost_models["medium"]
        else:
            base = cost_models["low"]
        return ContentionCostModel(
            regime=base.regime,
            gpu_util_pct=gpu_u,
            cpu_util_pct=float(snap.cpu_util_pct),
            vram_free_ratio=float((snap.vram_free_mb or 2048.0) / max(1.0, snap.vram_total_mb or 4096.0)),
            lat_scale=base.lat_scale,
            energy_j=base.energy_j,
        )

    e2e_results: list[dict[str, Any]] = []
    shift_results: list[dict[str, Any]] = []

    with MultiTierInferenceEngine() as engine:
        # === Experiment A: Live Contention End-to-End Validation ===
        for regime in ("low", "high"):
            print(f"\n=== Live E2E Benchmark — Contention: {regime.upper()} ({len(clean_cache)} held-out images) ===")
            bandit = LinUCBPolicy(alpha_ucb=0.25)

            def _sel_e3(feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> int:
                assert feat is not None
                return e3_rule.decide(feat.to_dict(), _live_cost_from_snap(snap), ucfg).final_tier

            def _sel_e4(feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> int:
                assert feat is not None
                return e4_router.decide(feat.to_dict(), _live_cost_from_snap(snap), ucfg).final_tier

            def _sel_e5(feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> int:
                assert feat is not None
                x = extract_bandit_context(feat.to_dict(), _live_cost_from_snap(snap), ucfg, bandit.ema_latency_ms)
                return bandit.decide_from_context(x).final_tier

            def _hook_e5(tier: int, f1: float, tot_ms: float, feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> None:
                c = _live_cost_from_snap(snap)
                r = compute_utility(f1, tot_ms, c.energy_j[tier], ucfg)
                bandit.update(arm=tier, reward=r, observed_latency_ms=tot_ms)

            policy_runs: list[tuple[str, Callable[[ComplexityFeatures | None, ResourceSnapshot], int], bool, Any]] = [
                ("E1_Fixed_T1_yolo11s", lambda f, s: 0, False, None),
                ("E2b_Fixed_T2_yolo11m", lambda f, s: 1, False, None),
                ("E2_Fixed_T3_yolo11x", lambda f, s: 2, False, None),
                ("E3_Rule_Joint", _sel_e3, True, None),
                ("E4_Supervised_PreRoute", _sel_e4, True, None),
                ("E5a_LinUCB_Online", _sel_e5, True, _hook_e5),
            ]

            for pname, sel_fn, uses_pre, hook_fn in policy_runs:
                res = run_live_policy(
                    engine, coco_gt, clean_cache, sel_fn, uses_pre, regime, post_frame_hook=hook_fn
                )
                res["policy"] = pname
                e2e_results.append(res)
                cm = res["coco_metrics"]
                print(
                    f"  {pname:24s} | mAP50:95={cm['mAP_50_95']:.4f} | mAP50={cm['mAP_50']:.4f} | "
                    f"Lat={res['total_lat_mean_ms']:6.1f}ms (P95={res['total_lat_p95_ms']:6.1f}ms) | "
                    f"E={res['gpu_energy_per_frame_j']}J | Mix={res['tier_pct']}"
                )
                time.sleep(2.0)

        # === Experiment B: Zero-Shot Unseen Visual Domain Shift ===
        print(f"\n=== Zero-Shot Unseen Visual Domain Shift ({len(clean_cache)} images per shift) ===")
        for shift in PERTURBATIONS:
            shifted_cache = [
                (img_id, apply_perturbation(img, shift, seed=args.seed + img_id), gt_b, gt_c)
                for img_id, img, gt_b, gt_c in clean_cache
            ]

            def _sel_e3_s(feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> int:
                assert feat is not None
                return e3_rule.decide(feat.to_dict(), _live_cost_from_snap(snap), ucfg).final_tier

            def _sel_e4_s(feat: ComplexityFeatures | None, snap: ResourceSnapshot) -> int:
                assert feat is not None
                return e4_router.decide(feat.to_dict(), _live_cost_from_snap(snap), ucfg).final_tier

            for pname, sel_fn, uses_pre in (
                ("E1_Fixed_T1_yolo11s", lambda f, s: 0, False),
                ("E2_Fixed_T3_yolo11x", lambda f, s: 2, False),
                ("E3_Rule_Joint", _sel_e3_s, True),
                ("E4_Supervised_PreRoute", _sel_e4_s, True),
            ):
                res = run_live_policy(engine, coco_gt, shifted_cache, sel_fn, uses_pre, "low")
                res["policy"] = pname
                res["domain_shift"] = shift
                shift_results.append(res)
                cm = res["coco_metrics"]
                print(
                    f"  [{shift:11s}] {pname:24s} | mAP50:95={cm['mAP_50_95']:.4f} | "
                    f"Lat={res['total_lat_mean_ms']:6.1f}ms | E={res['gpu_energy_per_frame_j']}J | "
                    f"Mix={res['tier_pct']}"
                )
            time.sleep(2.0)

    args.out_e2e.parent.mkdir(parents=True, exist_ok=True)
    args.out_e2e.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "eval_images": len(clean_cache),
                "results": e2e_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    args.out_shift.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "eval_images": len(clean_cache),
                "results": shift_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved live E2E -> {args.out_e2e}")
    print(f"Saved domain shift -> {args.out_shift}")


if __name__ == "__main__":
    main()
