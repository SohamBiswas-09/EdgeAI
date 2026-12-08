"""Static, Oracle, Random-Stratified, Resource-Only, Content-Cascade, and Rule-Based policies."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import ContentionCostModel, PolicyDecision, UtilityConfig, compute_utility


class StaticPolicy:
    """Fixed-tier baseline (E1: tier=0, E2b: tier=1, E2: tier=2)."""

    def __init__(self, tier: int) -> None:
        if tier not in (0, 1, 2):
            raise ValueError("tier must be 0, 1, or 2")
        self.tier = tier

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        return PolicyDecision(final_tier=self.tier, cascaded=False, decide_ms=0.0)


class OraclePolicy:
    """Offline hindsight upper bound: omnisciently selects argmax_k U(k) per frame."""

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        qs = (float(row["q_t1"]), float(row["q_t2"]), float(row["q_t3"]))
        lats = (
            float(row["lat_t1_ms"]) * cost.lat_scale[0],
            float(row["lat_t2_ms"]) * cost.lat_scale[1],
            float(row["lat_t3_ms"]) * cost.lat_scale[2],
        )
        utils = [compute_utility(qs[k], lats[k], cost.energy_j[k], cfg) for k in range(3)]
        best_tier = int(np.argmax(utils))
        return PolicyDecision(final_tier=best_tier, cascaded=False, decide_ms=0.0)


class RandomStratifiedPolicy:
    """Randomly samples tiers using a target distribution (proves frame-awareness matters)."""

    def __init__(self, probs: tuple[float, float, float], seed: int = 42) -> None:
        p = np.asarray(probs, dtype=np.float64)
        p = p / np.sum(p)
        self.probs = p
        self.rng = np.random.default_rng(seed)

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        tier = int(self.rng.choice(3, p=self.probs))
        return PolicyDecision(final_tier=tier, cascaded=False, decide_ms=0.0)


class ResourceOnlyPolicy:
    """Selects tier solely from hardware GPU utilization and latency SLO headroom."""

    def __init__(self, gpu_med_thresh: float = 55.0, gpu_high_thresh: float = 75.0) -> None:
        self.gpu_med_thresh = gpu_med_thresh
        self.gpu_high_thresh = gpu_high_thresh

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        t0 = time.perf_counter()
        if cost.gpu_util_pct >= self.gpu_high_thresh or cfg.latency_slo_ms <= 65.0:
            tier = 0
        elif cost.gpu_util_pct >= self.gpu_med_thresh or cfg.latency_slo_ms <= 110.0:
            tier = 1
        else:
            tier = 2
        return PolicyDecision(
            final_tier=tier, cascaded=False, decide_ms=(time.perf_counter() - t0) * 1000.0
        )


class ContentOnlyCascadePolicy:
    """NoScope/AppealNet-style cascade: runs Tier 1, escalates on low confidence / small boxes."""

    def __init__(
        self,
        conf_t2_thresh: float = 0.72,
        conf_t3_thresh: float = 0.58,
        small_ratio_thresh: float = 0.35,
    ) -> None:
        self.conf_t2_thresh = conf_t2_thresh
        self.conf_t3_thresh = conf_t3_thresh
        self.small_ratio_thresh = small_ratio_thresh

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        t0 = time.perf_counter()
        conf_mean = float(row["t1_conf_mean"])
        conf_min = float(row["t1_conf_min"])
        small_ratio = float(row["t1_small_box_ratio"])
        num_pred = int(row["t1_num_pred"])

        if num_pred == 0:
            # Empty Tier-1 prediction may indicate missed small/obscured objects -> escalate to T2
            tier, cascaded = 1, True
        elif conf_mean < self.conf_t3_thresh or (
            conf_min < 0.32 and small_ratio >= self.small_ratio_thresh
        ):
            tier, cascaded = 2, True
        elif conf_mean < self.conf_t2_thresh or small_ratio >= self.small_ratio_thresh:
            tier, cascaded = 1, True
        else:
            tier, cascaded = 0, False

        return PolicyDecision(
            final_tier=tier, cascaded=cascaded, decide_ms=(time.perf_counter() - t0) * 1000.0
        )


class RuleBasedJointPolicy:
    """Strategy 2 (E3): Joint pre-inference complexity + hardware contention rule policy."""

    def __init__(
        self,
        sobel_med_thresh: float = 0.22,
        sobel_high_thresh: float = 0.30,
        lap_high_thresh: float = 6.2,
        gpu_high_thresh: float = 75.0,
        gpu_med_thresh: float = 55.0,
    ) -> None:
        self.sobel_med_thresh = sobel_med_thresh
        self.sobel_high_thresh = sobel_high_thresh
        self.lap_high_thresh = lap_high_thresh
        self.gpu_high_thresh = gpu_high_thresh
        self.gpu_med_thresh = gpu_med_thresh

    def decide(self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig) -> PolicyDecision:
        t0 = time.perf_counter()
        sobel_mean = float(row["sobel_mean"])
        lap_var = float(row["laplacian_var"])

        # Step 1: Content-based desired tier
        if sobel_mean >= self.sobel_high_thresh or lap_var >= self.lap_high_thresh:
            desired = 2
        elif sobel_mean >= self.sobel_med_thresh:
            desired = 1
        else:
            desired = 0

        # Step 2: Resource-aware down-scaling under contention or tight SLO
        if cost.gpu_util_pct >= self.gpu_high_thresh or cfg.latency_slo_ms <= 65.0:
            tier = min(desired, 0)
        elif cost.gpu_util_pct >= self.gpu_med_thresh or cfg.latency_slo_ms <= 105.0:
            tier = min(desired, 1)
        else:
            tier = desired

        return PolicyDecision(
            final_tier=tier, cascaded=False, decide_ms=(time.perf_counter() - t0) * 1000.0
        )
