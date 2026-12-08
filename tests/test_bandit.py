"""Unit tests for LinUCB and Discounted LinUCB contextual bandits."""

from __future__ import annotations

import numpy as np

from adaptive_edge.policies import DiscountedLinUCBPolicy, LinUCBPolicy


def test_sherman_morrison_matches_exact_inverse() -> None:
    rng = np.random.default_rng(42)
    bandit = LinUCBPolicy(num_arms=3, context_dim=6, alpha_ucb=0.2, ridge_lambda=1.0)
    for _ in range(30):
        x = rng.normal(size=6)
        arm = int(rng.integers(0, 3))
        r = float(rng.uniform(-1.0, 1.0))
        bandit.update(arm=arm, reward=r, x=x)

    for k in range(3):
        exact_inv = np.linalg.inv(bandit.A[k])
        assert np.allclose(bandit.A_inv[k], exact_inv, atol=1e-7)


def test_discounted_linucb_adapts_faster_to_regime_flip() -> None:
    rng = np.random.default_rng(7)
    stat = LinUCBPolicy(num_arms=3, context_dim=4, alpha_ucb=0.2, ridge_lambda=1.0)
    disc = DiscountedLinUCBPolicy(
        num_arms=3, context_dim=4, alpha_ucb=0.2, ridge_lambda=1.0, discount_gamma=0.95
    )

    # Phase 1: arm 2 is best (+1.0), arm 0 is worst (0.0)
    for _ in range(150):
        x = np.array([1.0, float(rng.uniform()), float(rng.uniform()), 0.2])
        for b in (stat, disc):
            dec = b.decide_from_context(x)
            r = 1.0 if dec.final_tier == 2 else 0.1
            b.update(dec.final_tier, r, x=x)

    # Phase 2: sudden regime flip -> arm 0 is now best (+1.0), arm 2 is penalized (-1.0)
    stat_hits = 0
    disc_hits = 0
    for _ in range(120):
        x = np.array([1.0, float(rng.uniform()), float(rng.uniform()), 0.9])
        for name, b in (("stat", stat), ("disc", disc)):
            dec = b.decide_from_context(x)
            r = 1.0 if dec.final_tier == 0 else -1.0
            b.update(dec.final_tier, r, x=x)
            if dec.final_tier == 0:
                if name == "stat":
                    stat_hits += 1
                else:
                    disc_hits += 1

    assert disc_hits >= stat_hits
    assert disc_hits > 60


def test_bandit_decision_latency_sub_1ms() -> None:
    bandit = DiscountedLinUCBPolicy(num_arms=3, context_dim=12)
    x = np.ones(12, dtype=np.float64)
    _ = bandit.decide_from_context(x)
    times = [bandit.decide_from_context(x).decide_ms for _ in range(50)]
    assert float(np.percentile(times, 95)) < 1.0
