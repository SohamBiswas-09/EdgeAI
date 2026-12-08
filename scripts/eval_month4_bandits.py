"""Month 4: Online Contextual Bandit Evaluation Under Non-Stationary & Unseen Contention.

Evaluates a 1,200-frame streaming workload cycling across 4 contention phases:
  Phase 1 (0-299):     low contention (measured)
  Phase 2 (300-599):   UNSEEN severe_spike contention (3.5x T3 latency, 2.5x T1/T2)
  Phase 3 (600-899):   medium contention (measured)
  Phase 4 (900-1199):  high contention (measured)

Compares:
  - Static tiers (E1, E2b, E2)
  - E3_Rule_Joint
  - E4_Supervised_Stale (offline cost model assumes 'low' contention -> drifts!)
  - E4_Supervised_OnlineCost (offline quality predictor + live contention cost model)
  - E5a_LinUCB_Full (stationary bandit, full feedback upper bound)
  - E5a_DLinUCB_Full (discounted bandit, full feedback)
  - E5a_DLinUCB_Audit10pct (realistic deployment: observed latency/energy on 100% of frames,
    offline quality prior + 10% periodic Tier-3 teacher audit, audit cost honestly included!)
  - Oracle_UpperBound

Reports 5-seed mean +/- 95% CI for Utility, Cumulative Regret, F1, Latency, SLO Violations,
Energy/Frame, and per-phase adaptation under the unseen severe spike.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adaptive_edge.policies import (
    ContentionCostModel,
    DiscountedLinUCBPolicy,
    LinUCBPolicy,
    OraclePolicy,
    RuleBasedJointPolicy,
    StaticPolicy,
    SupervisedPreRouter,
    UtilityConfig,
    compute_utility,
)


def _ci95(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    return float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)))


def _strip_gt(row: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in row.items()
        if k
        not in (
            "num_gt",
            "q_t1",
            "q_t2",
            "q_t3",
            "gain_t2_vs_t1",
            "gain_t3_vs_t1",
            "gain_t3_vs_t2",
        )
    }


def run_stream_policy(
    name: str,
    policy: Any,
    stream_rows: list[dict[str, Any]],
    stream_costs: list[ContentionCostModel],
    cfg: UtilityConfig,
    stale_cost: ContentionCostModel | None = None,
    online_mode: str = "none",  # "none" | "full" | "audit10"
    quality_prior: SupervisedPreRouter | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 999)
    qualities: list[float] = []
    latencies: list[float] = []
    energies: list[float] = []
    utilities: list[float] = []
    decide_times: list[float] = []
    phase_utils: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    tier_counts = [0, 0, 0]

    includes_pre = name not in ("E1_Fixed_T1", "E2b_Fixed_T2", "E2_Fixed_T3", "Oracle_UpperBound")
    phase_len = len(stream_rows) // 4

    for t, (row, true_cost) in enumerate(zip(stream_rows, stream_costs, strict=True)):
        phase = min(3, t // phase_len)
        obs_cost = stale_cost if stale_cost is not None else true_cost
        pol_input = row if isinstance(policy, OraclePolicy) else _strip_gt(row)

        dec = policy.decide(pol_input, obs_cost, cfg)
        k = dec.final_tier
        tier_counts[k] += 1

        q_actual = float(row[f"q_t{k + 1}"])
        lat_k = float(row[f"lat_t{k + 1}_ms"]) * true_cost.lat_scale[k]
        e_k = true_cost.energy_j[k]
        overhead_ms = (float(row["extract_ms"]) if includes_pre else 0.0) + dec.decide_ms

        # Realistic 10% teacher audit: on 10% of frames where k < 2, also run Tier 3 to audit
        audit_triggered = online_mode == "audit10" and (rng.random() < 0.10)
        if audit_triggered and k < 2:
            lat_total = lat_k + float(row["lat_t3_ms"]) * true_cost.lat_scale[2] + overhead_ms
            e_total = e_k + true_cost.energy_j[2]
        else:
            lat_total = lat_k + overhead_ms
            e_total = e_k

        u_true = compute_utility(q_actual, lat_total, e_total, cfg)

        # Online bandit feedback update
        if online_mode == "full":
            policy.update(arm=k, reward=u_true, observed_latency_ms=lat_total)
        elif online_mode == "audit10":
            # Latency & energy are ALWAYS observable locally; quality uses offline prior
            # unless teacher audit ran (in which case we observe exact agreement/quality).
            if audit_triggered:
                q_est = q_actual
            elif quality_prior is not None:
                x_feat = np.array(
                    [[float(pol_input[c]) for c in quality_prior.feature_cols]], dtype=np.float64
                )
                q_est = float(np.clip(quality_prior._q_models[k].booster_.predict(x_feat)[0], 0.0, 1.0))
            else:
                q_est = (0.71, 0.74, 0.77)[k]
            r_est = compute_utility(q_est, lat_k + overhead_ms, e_k, cfg)
            policy.update(arm=k, reward=r_est, observed_latency_ms=lat_total)

        qualities.append(q_actual)
        latencies.append(lat_total)
        energies.append(e_total)
        utilities.append(u_true)
        decide_times.append(dec.decide_ms)
        phase_utils[phase].append(u_true)

    n = len(stream_rows)
    lat_arr = np.asarray(latencies, dtype=np.float64)
    u_arr = np.asarray(utilities, dtype=np.float64)
    return {
        "mean_f1": float(np.mean(qualities)),
        "mean_lat_ms": float(np.mean(lat_arr)),
        "p95_lat_ms": float(np.percentile(lat_arr, 95)),
        "slo_viol_pct": float(np.mean(lat_arr > cfg.latency_slo_ms) * 100.0),
        "mean_energy_j": float(np.mean(energies)),
        "mean_utility": float(np.mean(u_arr)),
        "total_utility": float(np.sum(u_arr)),
        "mean_decide_ms": float(np.mean(decide_times)),
        "tier_pct": [round(100.0 * c / n, 1) for c in tier_counts],
        "phase_mean_utility": [round(float(np.mean(phase_utils[p])), 4) for p in range(4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Month 4 non-stationary bandit study.")
    parser.add_argument(
        "--dataset", type=Path, default=Path("results/month2_coco500_dataset.csv")
    )
    parser.add_argument(
        "--cost-models", type=Path, default=Path("results/month3_contention_cost_models.json")
    )
    parser.add_argument(
        "--out-json", type=Path, default=Path("results/month4_bandit_comparison.json")
    )
    parser.add_argument(
        "--out-csv", type=Path, default=Path("results/month4_bandit_summary.csv")
    )
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    cost_data = json.loads(args.cost_models.read_text(encoding="utf-8"))["cost_models"]
    measured_costs = {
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

    # Unseen severe contention spike (never present during offline training)
    unseen_spike = ContentionCostModel(
        regime="unseen_severe_spike",
        gpu_util_pct=96.0,
        cpu_util_pct=88.0,
        vram_free_ratio=0.45,
        lat_scale=(2.50, 2.80, 3.60),
        energy_j=(1.95, 2.55, 5.40),
    )

    phase_schedule = [
        measured_costs["low"],
        unseen_spike,
        measured_costs["medium"],
        measured_costs["high"],
    ]

    ucfg = UtilityConfig(
        alpha=0.70,
        beta=0.18,
        gamma=0.12,
        latency_slo_ms=105.0,
        energy_ref_j=1.72,
        slo_penalty_lambda=0.35,
    )

    seeds = [42, 43, 44, 45, 46]
    per_policy: dict[str, list[dict[str, Any]]] = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_train = int(0.60 * len(df))
        train_df = df.iloc[idx[:n_train]].reset_index(drop=True)
        pool_df = df.iloc[idx[n_train:]].reset_index(drop=True)

        # Build 1,200-frame non-stationary stream (300 frames per phase) sampled from held-out pool
        stream_indices = rng.integers(0, len(pool_df), size=1200)
        stream_rows = [pool_df.iloc[int(i)].to_dict() for i in stream_indices]
        stream_costs = [phase_schedule[t // 300] for t in range(1200)]

        e4_model = SupervisedPreRouter(seed=seed).fit(train_df)

        specs: list[tuple[str, Any, ContentionCostModel | None, str, SupervisedPreRouter | None]] = [
            ("E1_Fixed_T1", StaticPolicy(0), None, "none", None),
            ("E2b_Fixed_T2", StaticPolicy(1), None, "none", None),
            ("E2_Fixed_T3", StaticPolicy(2), None, "none", None),
            ("E3_Rule_Joint", RuleBasedJointPolicy(), None, "none", None),
            ("E4_Supervised_StaleCost", e4_model, measured_costs["low"], "none", None),
            ("E4_Supervised_LiveCost", e4_model, None, "none", None),
            ("E5a_LinUCB_Full", LinUCBPolicy(alpha_ucb=0.25), None, "full", None),
            (
                "E5a_DLinUCB_Full",
                DiscountedLinUCBPolicy(alpha_ucb=0.25, discount_gamma=0.97),
                None,
                "full",
                None,
            ),
            (
                "E5a_DLinUCB_Audit10pct",
                DiscountedLinUCBPolicy(alpha_ucb=0.25, discount_gamma=0.97),
                None,
                "audit10",
                e4_model,
            ),
            ("Oracle_UpperBound", OraclePolicy(), None, "none", None),
        ]

        for pname, pol, stale_c, mode, prior in specs:
            res = run_stream_policy(
                pname,
                pol,
                stream_rows,
                stream_costs,
                ucfg,
                stale_cost=stale_c,
                online_mode=mode,
                quality_prior=prior,
                seed=seed,
            )
            per_policy.setdefault(pname, []).append(res)

    oracle_total_u = [r["total_utility"] for r in per_policy["Oracle_UpperBound"]]
    summary_rows: list[dict[str, Any]] = []
    for pname, runs in per_policy.items():
        regrets = [o - r["total_utility"] for o, r in zip(oracle_total_u, runs, strict=True)]
        phase_means = np.mean([r["phase_mean_utility"] for r in runs], axis=0)
        tier_means = np.mean([r["tier_pct"] for r in runs], axis=0)
        summary_rows.append(
            {
                "policy": pname,
                "utility_mean": round(float(np.mean([r["mean_utility"] for r in runs])), 4),
                "utility_ci95": round(_ci95([r["mean_utility"] for r in runs]), 4),
                "cum_regret_mean": round(float(np.mean(regrets)), 2),
                "f1_mean": round(float(np.mean([r["mean_f1"] for r in runs])), 4),
                "lat_mean_ms": round(float(np.mean([r["mean_lat_ms"] for r in runs])), 2),
                "lat_p95_ms": round(float(np.mean([r["p95_lat_ms"] for r in runs])), 2),
                "slo_viol_pct": round(float(np.mean([r["slo_viol_pct"] for r in runs])), 2),
                "energy_j": round(float(np.mean([r["mean_energy_j"] for r in runs])), 4),
                "decide_ms": round(float(np.mean([r["mean_decide_ms"] for r in runs])), 4),
                "u_phase1_low": round(float(phase_means[0]), 4),
                "u_phase2_unseen_spike": round(float(phase_means[1]), 4),
                "u_phase3_medium": round(float(phase_means[2]), 4),
                "u_phase4_high": round(float(phase_means[3]), 4),
                "t1_pct": round(float(tier_means[0]), 1),
                "t2_pct": round(float(tier_means[1]), 1),
                "t3_pct": round(float(tier_means[2]), 1),
            }
        )

    out_df = pd.DataFrame(summary_rows).sort_values("utility_mean", ascending=False)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stream_length": 1200,
        "phases": ["low", "unseen_severe_spike", "medium", "high"],
        "num_seeds": len(seeds),
        "summary": out_df.to_dict(orient="records"),
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Month 4 Non-Stationary 1,200-Frame Stream (5-Seed Mean) ===")
    for _, r in out_df.iterrows():
        print(
            f"  {r['policy']:24s} | U={r['utility_mean']:+.4f} (Regret={r['cum_regret_mean']:6.1f}) | "
            f"SpikeU={r['u_phase2_unseen_spike']:+.4f} | F1={r['f1_mean']:.4f} | "
            f"Lat={r['lat_mean_ms']:6.1f}ms | E={r['energy_j']:.3f}J | Dec={r['decide_ms']:.3f}ms"
        )
    print(f"\nSaved -> {args.out_csv} and {args.out_json}")


if __name__ == "__main__":
    main()
