"""Month 3, Step 2: 5-Seed Evaluation of All Selection Policies Across Contention Regimes.

Compares:
  - E1: Fixed Tier 1 (yolo11s)
  - E2b: Fixed Tier 2 (yolo11m)
  - E2: Fixed Tier 3 (yolo11x)
  - Random-Stratified (matching E4-PreRoute tier distribution)
  - Resource-Only Heuristic
  - Content-Only Cascade (NoScope/AppealNet style)
  - E3: Rule-Based Joint Policy
  - E4-PreRoute: Cost-Sensitive Supervised LightGBM (zero-DNN pre-inference only)
  - E4-HybridCascade: Cost-Sensitive Supervised LightGBM (pre + post-T1 with cascade penalty)
  - Offline Hindsight Oracle (upper bound)

Strictly accounts for pre-analysis overhead, policy decision latency, and cascaded
double-execution penalties (L1 + Lk, E1 + Ek) across 5 train/test seeds.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from adaptive_edge.policies import (
    ContentionCostModel,
    ContentOnlyCascadePolicy,
    OraclePolicy,
    RandomStratifiedPolicy,
    ResourceOnlyPolicy,
    RuleBasedJointPolicy,
    StaticPolicy,
    SupervisedHybridCascadeRouter,
    SupervisedPreRouter,
    UtilityConfig,
    compute_utility,
)


def evaluate_policy_on_split(
    policy: Any,
    test_df: pd.DataFrame,
    cost: ContentionCostModel,
    cfg: UtilityConfig,
    includes_pre_analyzer: bool,
) -> dict[str, Any]:
    """Evaluate a policy frame-by-frame with honest overhead and cascade accounting."""
    qualities: list[float] = []
    latencies: list[float] = []
    energies: list[float] = []
    utilities: list[float] = []
    decide_times: list[float] = []
    tier_counts = [0, 0, 0]
    cascade_count = 0

    for row in test_df.to_dict(orient="records"):
        # Strip ground-truth quality columns for non-Oracle policies to guarantee zero leakage
        if isinstance(policy, OraclePolicy):
            policy_input = row
        else:
            policy_input = {
                k: v
                for k, v in row.items()
                if k not in ("num_gt", "q_t1", "q_t2", "q_t3", "gain_t2_vs_t1", "gain_t3_vs_t1", "gain_t3_vs_t2")
            }

        dec = policy.decide(policy_input, cost, cfg)
        k = dec.final_tier
        tier_counts[k] += 1
        if dec.cascaded:
            cascade_count += 1

        q_actual = float(row[f"q_t{k + 1}"])
        lat_k = float(row[f"lat_t{k + 1}_ms"]) * cost.lat_scale[k]
        e_k = cost.energy_j[k]

        if dec.cascaded and k > 0:
            # Honest cascade cost: Tier 1 ran first AND then Tier k ran
            lat_infer = float(row["lat_t1_ms"]) * cost.lat_scale[0] + lat_k
            e_total = cost.energy_j[0] + e_k
        else:
            lat_infer = lat_k
            e_total = e_k

        overhead_ms = (float(row["extract_ms"]) if includes_pre_analyzer else 0.0) + dec.decide_ms
        lat_total = lat_infer + overhead_ms
        u = compute_utility(q_actual, lat_total, e_total, cfg)

        qualities.append(q_actual)
        latencies.append(lat_total)
        energies.append(e_total)
        utilities.append(u)
        decide_times.append(dec.decide_ms)

    n = len(test_df)
    lat_arr = np.asarray(latencies, dtype=np.float64)
    q_arr = np.asarray(qualities, dtype=np.float64)
    e_arr = np.asarray(energies, dtype=np.float64)
    u_arr = np.asarray(utilities, dtype=np.float64)

    return {
        "mean_f1": float(np.mean(q_arr)),
        "mean_lat_ms": float(np.mean(lat_arr)),
        "p95_lat_ms": float(np.percentile(lat_arr, 95)),
        "slo_violation_pct": float(np.mean(lat_arr > cfg.latency_slo_ms) * 100.0),
        "mean_energy_j": float(np.mean(e_arr)),
        "mean_utility": float(np.mean(u_arr)),
        "mean_decide_ms": float(np.mean(decide_times)),
        "tier_pct": [round(100.0 * c / n, 1) for c in tier_counts],
        "cascade_pct": round(100.0 * cascade_count / n, 1),
        "frame_utilities": u_arr,
        "frame_qualities": q_arr,
    }


def _ci95(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed Month 3 policy comparison.")
    parser.add_argument(
        "--dataset", type=Path, default=Path("results/month2_coco500_dataset.csv")
    )
    parser.add_argument(
        "--cost-models", type=Path, default=Path("results/month3_contention_cost_models.json")
    )
    parser.add_argument(
        "--out-json", type=Path, default=Path("results/month3_policy_comparison.json")
    )
    parser.add_argument(
        "--out-csv", type=Path, default=Path("results/month3_pareto_summary.csv")
    )
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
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

    operating_points: dict[str, UtilityConfig] = {
        "balanced": UtilityConfig(
            alpha=0.70, beta=0.18, gamma=0.12, latency_slo_ms=105.0, energy_ref_j=1.72, slo_penalty_lambda=0.35
        ),
        "quality_first": UtilityConfig(
            alpha=0.85, beta=0.09, gamma=0.06, latency_slo_ms=130.0, energy_ref_j=1.72, slo_penalty_lambda=0.25
        ),
        "efficiency_first": UtilityConfig(
            alpha=0.50, beta=0.30, gamma=0.20, latency_slo_ms=80.0, energy_ref_j=1.72, slo_penalty_lambda=0.45
        ),
    }

    seeds = [42, 43, 44, 45, 46]
    summary_rows: list[dict[str, Any]] = []
    wilcoxon_tests: list[dict[str, Any]] = []

    for op_name, ucfg in operating_points.items():
        for regime in ("low", "medium", "high"):
            cost = cost_models[regime]
            per_policy_runs: dict[str, list[dict[str, Any]]] = {}

            for seed in seeds:
                rng = np.random.default_rng(seed)
                idx = np.arange(len(df))
                rng.shuffle(idx)
                n_train = int(0.70 * len(df))
                train_df = df.iloc[idx[:n_train]].reset_index(drop=True)
                test_df = df.iloc[idx[n_train:]].reset_index(drop=True)

                e4_pre = SupervisedPreRouter(seed=seed).fit(train_df)
                e4_hyb = SupervisedHybridCascadeRouter(seed=seed).fit(train_df)

                # Evaluate E4-PreRoute first so Random-Stratified can match its exact tier mix
                res_pre = evaluate_policy_on_split(e4_pre, test_df, cost, ucfg, includes_pre_analyzer=True)
                pre_probs = tuple(max(1e-6, p / 100.0) for p in res_pre["tier_pct"])

                policies: list[tuple[str, Any, bool]] = [
                    ("E1_Fixed_T1_yolo11s", StaticPolicy(0), False),
                    ("E2b_Fixed_T2_yolo11m", StaticPolicy(1), False),
                    ("E2_Fixed_T3_yolo11x", StaticPolicy(2), False),
                    ("Random_Stratified", RandomStratifiedPolicy(pre_probs, seed=seed), False),
                    ("Resource_Only", ResourceOnlyPolicy(), False),
                    ("Content_Only_Cascade", ContentOnlyCascadePolicy(), False),
                    ("E3_Rule_Joint", RuleBasedJointPolicy(), True),
                    ("E4_Supervised_HybridCascade", e4_hyb, True),
                    ("Oracle_UpperBound", OraclePolicy(), False),
                ]

                per_policy_runs.setdefault("E4_Supervised_PreRoute", []).append(res_pre)
                for pname, pol, uses_pre in policies:
                    res = evaluate_policy_on_split(pol, test_df, cost, ucfg, includes_pre_analyzer=uses_pre)
                    per_policy_runs.setdefault(pname, []).append(res)

            # Aggregate 5-seed stats
            for pname, runs in per_policy_runs.items():
                f1s = [r["mean_f1"] for r in runs]
                lats = [r["mean_lat_ms"] for r in runs]
                p95s = [r["p95_lat_ms"] for r in runs]
                slos = [r["slo_violation_pct"] for r in runs]
                engs = [r["mean_energy_j"] for r in runs]
                utils = [r["mean_utility"] for r in runs]
                decs = [r["mean_decide_ms"] for r in runs]
                t_pct = np.mean([r["tier_pct"] for r in runs], axis=0)
                casc_pct = float(np.mean([r["cascade_pct"] for r in runs]))

                summary_rows.append(
                    {
                        "operating_point": op_name,
                        "regime": regime,
                        "policy": pname,
                        "f1_mean": round(float(np.mean(f1s)), 4),
                        "f1_ci95": round(_ci95(f1s), 4),
                        "lat_mean_ms": round(float(np.mean(lats)), 2),
                        "lat_p95_ms": round(float(np.mean(p95s)), 2),
                        "slo_viol_pct": round(float(np.mean(slos)), 2),
                        "energy_j": round(float(np.mean(engs)), 4),
                        "utility_mean": round(float(np.mean(utils)), 4),
                        "utility_ci95": round(_ci95(utils), 4),
                        "decide_ms": round(float(np.mean(decs)), 4),
                        "t1_pct": round(float(t_pct[0]), 1),
                        "t2_pct": round(float(t_pct[1]), 1),
                        "t3_pct": round(float(t_pct[2]), 1),
                        "cascade_pct": round(casc_pct, 1),
                    }
                )

            # Paired Wilcoxon test on frame utilities (pooled across seeds) for balanced operating point
            if op_name == "balanced":
                u_pre = np.concatenate([r["frame_utilities"] for r in per_policy_runs["E4_Supervised_PreRoute"]])
                for cmp_name in ("E1_Fixed_T1_yolo11s", "E2_Fixed_T3_yolo11x", "Random_Stratified", "Content_Only_Cascade", "E3_Rule_Joint", "E4_Supervised_HybridCascade"):
                    u_cmp = np.concatenate([r["frame_utilities"] for r in per_policy_runs[cmp_name]])
                    diff = u_pre - u_cmp
                    if np.allclose(diff, 0.0):
                        pval = 1.0
                    else:
                        pval = float(wilcoxon(diff).pvalue)
                    wilcoxon_tests.append(
                        {
                            "regime": regime,
                            "comparison": f"E4_PreRoute vs {cmp_name}",
                            "mean_utility_delta": round(float(np.mean(diff)), 5),
                            "wilcoxon_p_value": round(pval, 6),
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_csv, index=False)

    out_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "num_seeds": len(seeds),
        "test_split_fraction": 0.30,
        "wilcoxon_balanced": wilcoxon_tests,
        "summary": summary_rows,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Print balanced operating point table for immediate inspection
    bal = summary_df[summary_df["operating_point"] == "balanced"]
    print("\n=== Month 3 Balanced Operating Point (5-Seed Mean, Overhead & Cascade Penalty Included) ===")
    for regime in ("low", "medium", "high"):
        print(f"\n--- Contention Regime: {regime.upper()} ---")
        sub = bal[bal["regime"] == regime].sort_values("utility_mean", ascending=False)
        for _, r in sub.iterrows():
            print(
                f"  {r['policy']:28s} | U={r['utility_mean']:+.4f} | F1={r['f1_mean']:.4f} | "
                f"Lat={r['lat_mean_ms']:6.1f}ms (P95={r['lat_p95_ms']:6.1f}ms, SLO={r['slo_viol_pct']:4.1f}%) | "
                f"E={r['energy_j']:.3f}J | Mix=[{r['t1_pct']:4.1f}/{r['t2_pct']:4.1f}/{r['t3_pct']:4.1f}]"
            )
    print(f"\nSaved -> {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()
