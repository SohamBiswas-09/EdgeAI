"""Unit tests for Month 3 policies: leak-freedom, cascade penalties, and decision latency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adaptive_edge.policies import (
    POST_TIER1_COLS,
    PRE_INFERENCE_COLS,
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


def _make_synthetic_dataset(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        hard = i % 2 == 0
        row = {c: float(rng.uniform(0.1, 0.9)) for c in PRE_INFERENCE_COLS}
        row["sobel_mean"] = 0.35 if hard else 0.12
        row["extract_ms"] = 1.4
        row["t1_num_pred"] = 8 if hard else 2
        row["t1_conf_mean"] = 0.50 if hard else 0.85
        row["t1_conf_min"] = 0.28 if hard else 0.70
        row["t1_conf_std"] = 0.18 if hard else 0.05
        row["t1_small_box_ratio"] = 0.50 if hard else 0.05
        row["q_t1"] = 0.55 if hard else 0.92
        row["q_t2"] = 0.78 if hard else 0.93
        row["q_t3"] = 0.90 if hard else 0.93
        row["lat_t1_ms"] = 40.0
        row["lat_t2_ms"] = 55.0
        row["lat_t3_ms"] = 85.0
        rows.append(row)
    return pd.DataFrame(rows)


def test_no_ground_truth_in_feature_schemas() -> None:
    forbidden = {"num_gt", "q_t1", "q_t2", "q_t3", "gain_t3_vs_t1", "gain_t2_vs_t1"}
    assert forbidden.isdisjoint(set(PRE_INFERENCE_COLS))
    assert forbidden.isdisjoint(set(POST_TIER1_COLS))


def test_utility_slo_hinge_penalizes_violation() -> None:
    cfg = UtilityConfig(alpha=0.6, beta=0.2, gamma=0.2, latency_slo_ms=80.0, slo_penalty_lambda=0.5)
    u_under = compute_utility(0.8, 70.0, 1.0, cfg)
    u_over = compute_utility(0.8, 120.0, 1.0, cfg)
    assert u_under > u_over


def test_oracle_and_static_policies() -> None:
    df = _make_synthetic_dataset(10)
    cost = ContentionCostModel("low", 40.0, 30.0, 0.7, (1.0, 1.0, 1.0), (0.5, 1.0, 1.8))
    cfg = UtilityConfig(alpha=0.85, beta=0.10, gamma=0.05, latency_slo_ms=120.0)

    easy_row = df.iloc[1].to_dict()
    hard_row = df.iloc[0].to_dict()
    oracle = OraclePolicy()
    assert oracle.decide(easy_row, cost, cfg).final_tier == 0
    assert oracle.decide(hard_row, cost, cfg).final_tier in (1, 2)
    assert StaticPolicy(2).decide(easy_row, cost, cfg).final_tier == 2


def test_resource_and_rule_policies_downscale_under_high_contention() -> None:
    df = _make_synthetic_dataset(4)
    hard_row = df.iloc[0].to_dict()
    low_cost = ContentionCostModel("low", 35.0, 30.0, 0.7, (1.0, 1.0, 1.0), (0.5, 1.0, 1.8))
    high_cost = ContentionCostModel("high", 85.0, 60.0, 0.7, (1.8, 1.8, 1.8), (0.9, 1.5, 2.5))
    cfg = UtilityConfig(latency_slo_ms=140.0)

    res_pol = ResourceOnlyPolicy()
    rule_pol = RuleBasedJointPolicy()
    assert res_pol.decide(hard_row, low_cost, cfg).final_tier == 2
    assert res_pol.decide(hard_row, high_cost, cfg).final_tier == 0
    assert rule_pol.decide(hard_row, low_cost, cfg).final_tier == 2
    assert rule_pol.decide(hard_row, high_cost, cfg).final_tier == 0


def test_supervised_routers_train_and_decide_fast() -> None:
    df = _make_synthetic_dataset(120)
    cost = ContentionCostModel("low", 35.0, 30.0, 0.7, (1.0, 1.0, 1.0), (0.5, 1.0, 1.8))
    cfg = UtilityConfig(alpha=0.80, beta=0.12, gamma=0.08, latency_slo_ms=140.0)

    pre = SupervisedPreRouter(seed=42).fit(df)
    hyb = SupervisedHybridCascadeRouter(seed=42).fit(df)

    # Strip ground-truth columns before calling decide() to prove zero leakage
    test_row = {k: v for k, v in df.iloc[0].to_dict().items() if not k.startswith("q_t")}
    # Warm up LightGBM C++ booster once before checking steady-state latency
    _ = pre.decide(test_row, cost, cfg)
    _ = hyb.decide(test_row, cost, cfg)

    d_pre = pre.decide(test_row, cost, cfg)
    d_hyb = hyb.decide(test_row, cost, cfg)

    assert d_pre.final_tier in (0, 1, 2)
    assert d_pre.cascaded is False
    assert d_pre.decide_ms < 5.0
    assert d_hyb.final_tier in (0, 1, 2)
    assert d_hyb.cascaded == (d_hyb.final_tier > 0)
    assert d_hyb.decide_ms < 5.0

    rand_pol = RandomStratifiedPolicy((0.5, 0.3, 0.2), seed=42)
    assert rand_pol.decide(test_row, cost, cfg).final_tier in (0, 1, 2)
    casc = ContentOnlyCascadePolicy()
    assert casc.decide(test_row, cost, cfg).cascaded is True
