"""Month 2, Step 1: Empirical Audit of Pre-Inference vs. Post-Tier-1 Complexity Signals.

Runs PreInferenceAnalyzer on the 500 COCO val2017 images evaluated in Month 1, checks
that P95 extraction overhead is <2.0 ms, and computes Spearman rank correlations against:
  - Tier 1 (yolo11s) detection quality Q1 (f1_50)
  - Tier 3 vs Tier 1 quality gain (Q3 - Q1)
  - Ground-truth object density (diagnostic only, never used as an input feature)

Also compares zero-DNN pre-inference signals against post-Tier-1 cascade signals.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from adaptive_edge.analyzers import ComplexityFeatures, PreInferenceAnalyzer


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"rho": 0.0, "p_value": 1.0}
    res = spearmanr(x, y)
    return {"rho": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze complexity-to-accuracy correlation.")
    parser.add_argument(
        "--per-frame-csv", type=Path, default=Path("results/month1_coco500_per_frame.csv")
    )
    parser.add_argument("--val-dir", type=Path, default=Path("data/coco/val2017"))
    parser.add_argument(
        "--out-dataset", type=Path, default=Path("results/month2_coco500_dataset.csv")
    )
    parser.add_argument(
        "--out-corr", type=Path, default=Path("results/month2_complexity_correlation.json")
    )
    args = parser.parse_args()

    df = pd.read_csv(args.per_frame_csv)
    t1 = df[df["tier_key"] == "tier1_light"].set_index("image_id")
    t2 = df[df["tier_key"] == "tier2_medium"].set_index("image_id")
    t3 = df[df["tier_key"] == "tier3_heavy"].set_index("image_id")

    common_ids = sorted(t1.index.intersection(t2.index).intersection(t3.index))
    analyzer = PreInferenceAnalyzer()

    # Warm up OpenCV kernel paths
    first_img = cv2.imread(str(args.val_dir / t1.loc[common_ids[0], "file_name"]))
    for _ in range(10):
        _ = analyzer.analyze(first_img, is_video_stream=False)

    rows: list[dict[str, Any]] = []
    extract_times_ms: list[float] = []

    for img_id in common_ids:
        r1 = t1.loc[img_id]
        r2 = t2.loc[img_id]
        r3 = t3.loc[img_id]
        img = cv2.imread(str(args.val_dir / r1["file_name"]))
        if img is None:
            raise FileNotFoundError(f"Missing image: {r1['file_name']}")

        feat = analyzer.analyze(img, is_video_stream=False)
        extract_times_ms.append(feat.extract_ms)

        q1, q2, q3 = float(r1["f1_50"]), float(r2["f1_50"]), float(r3["f1_50"])
        rows.append(
            {
                "image_id": int(img_id),
                "file_name": str(r1["file_name"]),
                "num_gt": int(r1["num_gt"]),
                # Zero-DNN pre-inference features
                **feat.to_dict(),
                # Post-Tier-1 cascade features (observable ONLY after executing Tier 1)
                "t1_num_pred": int(r1["num_pred"]),
                "t1_conf_mean": float(r1["conf_mean"]),
                "t1_conf_min": float(r1["conf_min"]),
                "t1_conf_std": float(r1["conf_std"]),
                "t1_small_box_ratio": float(r1["small_box_ratio"]),
                # Per-tier qualities & latencies (targets for Oracle / evaluation)
                "q_t1": q1,
                "q_t2": q2,
                "q_t3": q3,
                "gain_t2_vs_t1": round(q2 - q1, 6),
                "gain_t3_vs_t1": round(q3 - q1, 6),
                "gain_t3_vs_t2": round(q3 - q2, 6),
                "lat_t1_ms": float(r1["latency_ms"]),
                "lat_t2_ms": float(r2["latency_ms"]),
                "lat_t3_ms": float(r3["latency_ms"]),
            }
        )

    joined = pd.DataFrame(rows)
    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(args.out_dataset, index=False)

    ext_arr = np.asarray(extract_times_ms, dtype=np.float64)
    pre_features = [f for f in ComplexityFeatures.feature_names() if f != "frame_diff_mean"]
    post_t1_features = [
        "t1_num_pred",
        "t1_conf_mean",
        "t1_conf_min",
        "t1_conf_std",
        "t1_small_box_ratio",
    ]
    targets = ["q_t1", "gain_t3_vs_t1", "gain_t2_vs_t1", "num_gt"]

    pre_corrs: dict[str, dict[str, dict[str, float]]] = {}
    for feat_name in pre_features:
        x = joined[feat_name].to_numpy(dtype=np.float64)
        pre_corrs[feat_name] = {
            tgt: _spearman_safe(x, joined[tgt].to_numpy(dtype=np.float64)) for tgt in targets
        }

    post_corrs: dict[str, dict[str, dict[str, float]]] = {}
    for feat_name in post_t1_features:
        x = joined[feat_name].to_numpy(dtype=np.float64)
        post_corrs[feat_name] = {
            tgt: _spearman_safe(x, joined[tgt].to_numpy(dtype=np.float64)) for tgt in targets
        }

    # Diagnostic summary: on what fraction of frames does Tier 1 already match or beat Tier 3?
    t1_matches_t3_pct = float(np.mean(joined["gain_t3_vs_t1"] <= 0.01) * 100.0)
    t3_big_gain_pct = float(np.mean(joined["gain_t3_vs_t1"] >= 0.10) * 100.0)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "num_images": len(joined),
        "extract_latency_ms": {
            "mean": round(float(np.mean(ext_arr)), 4),
            "p50": round(float(np.percentile(ext_arr, 50)), 4),
            "p95": round(float(np.percentile(ext_arr, 95)), 4),
            "p99": round(float(np.percentile(ext_arr, 99)), 4),
            "under_2ms_p95": bool(np.percentile(ext_arr, 95) < 2.0),
        },
        "tier_gap_distribution": {
            "pct_frames_t1_within_0.01_of_t3": round(t1_matches_t3_pct, 2),
            "pct_frames_t3_gains_at_least_0.10": round(t3_big_gain_pct, 2),
            "mean_gain_t3_vs_t1": round(float(joined["gain_t3_vs_t1"].mean()), 5),
        },
        "pre_inference_spearman": pre_corrs,
        "post_tier1_spearman": post_corrs,
    }

    args.out_corr.parent.mkdir(parents=True, exist_ok=True)
    args.out_corr.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Pre-Inference Analyzer Overhead ===")
    print(json.dumps(report["extract_latency_ms"], indent=2))
    print("\n=== Tier 1 vs Tier 3 Opportunity Distribution ===")
    print(json.dumps(report["tier_gap_distribution"], indent=2))
    print("\nTop Pre-Inference Correlations with Tier-1 Quality (q_t1) & Escalation Gain (gain_t3_vs_t1):")
    for f, d in pre_corrs.items():
        print(
            f"  {f:20s} | rho(q_t1)={d['q_t1']['rho']:+.4f} (p={d['q_t1']['p_value']:.4f}) | "
            f"rho(gain_t3)={d['gain_t3_vs_t1']['rho']:+.4f} (p={d['gain_t3_vs_t1']['p_value']:.4f})"
        )
    print("\nPost-Tier-1 Cascade Correlations:")
    for f, d in post_corrs.items():
        print(
            f"  {f:20s} | rho(q_t1)={d['q_t1']['rho']:+.4f} (p={d['q_t1']['p_value']:.4f}) | "
            f"rho(gain_t3)={d['gain_t3_vs_t1']['rho']:+.4f} (p={d['gain_t3_vs_t1']['p_value']:.4f})"
        )
    print(f"\nSaved joined dataset -> {args.out_dataset}")
    print(f"Saved correlation report -> {args.out_corr}")


if __name__ == "__main__":
    main()
