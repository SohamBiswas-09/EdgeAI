"""Strategy 3 (E4): Cost-Sensitive Supervised LightGBM Routers (Pre-Route & Hybrid Cascade).

Both routers learn to predict per-tier quality Q_hat_k(x) from strictly leak-free features
on the training split, then select the action maximizing expected multi-objective utility
under the live hardware contention cost model.
"""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from .base import (
    POST_TIER1_COLS,
    PRE_INFERENCE_COLS,
    ContentionCostModel,
    PolicyDecision,
    UtilityConfig,
    compute_utility,
)


def _make_regressor(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=80,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=15,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


class SupervisedPreRouter:
    """E4-PreRoute: Direct tier selection using ONLY zero-DNN pre-inference features + resource state."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.feature_cols = list(PRE_INFERENCE_COLS)
        self._q_models: list[lgb.LGBMRegressor] = []
        self._base_lat_ms: tuple[float, float, float] = (48.0, 53.0, 83.0)

    def fit(self, train_df: pd.DataFrame) -> SupervisedPreRouter:
        x_train = train_df[self.feature_cols].to_numpy(dtype=np.float64)
        self._q_models = []
        for idx, col in enumerate(("q_t1", "q_t2", "q_t3")):
            reg = _make_regressor(self.seed + idx)
            reg.fit(x_train, train_df[col].to_numpy(dtype=np.float64))
            self._q_models.append(reg)

        self._base_lat_ms = (
            float(train_df["lat_t1_ms"].median()),
            float(train_df["lat_t2_ms"].median()),
            float(train_df["lat_t3_ms"].median()),
        )
        return self

    def decide(
        self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        x = np.array([[float(row[c]) for c in self.feature_cols]], dtype=np.float64)
        pred_qs = [float(np.clip(m.booster_.predict(x)[0], 0.0, 1.0)) for m in self._q_models]

        extract_ms = float(row.get("extract_ms", 1.5))
        utils = [
            compute_utility(
                pred_qs[k],
                self._base_lat_ms[k] * cost.lat_scale[k] + extract_ms,
                cost.energy_j[k],
                cfg,
            )
            for k in range(3)
        ]
        tier = int(np.argmax(utils))
        return PolicyDecision(
            final_tier=tier, cascaded=False, decide_ms=(time.perf_counter() - t0) * 1000.0
        )


class SupervisedHybridCascadeRouter:
    """E4-HybridCascade: Runs Tier 1 first, then uses pre + post-T1 features to decide escalation.

    Honestly accounts for the cascade penalty: escalating to Tier k > 0 incurs
    total_latency = L_1 + L_k + overhead and total_energy = E_1 + E_k.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.feature_cols = list(PRE_INFERENCE_COLS) + list(POST_TIER1_COLS)
        self._q_models: list[lgb.LGBMRegressor] = []
        self._base_lat_ms: tuple[float, float, float] = (48.0, 53.0, 83.0)

    def fit(self, train_df: pd.DataFrame) -> SupervisedHybridCascadeRouter:
        x_train = train_df[self.feature_cols].to_numpy(dtype=np.float64)
        self._q_models = []
        for idx, col in enumerate(("q_t1", "q_t2", "q_t3")):
            reg = _make_regressor(self.seed + 100 + idx)
            reg.fit(x_train, train_df[col].to_numpy(dtype=np.float64))
            self._q_models.append(reg)

        self._base_lat_ms = (
            float(train_df["lat_t1_ms"].median()),
            float(train_df["lat_t2_ms"].median()),
            float(train_df["lat_t3_ms"].median()),
        )
        return self

    def decide(
        self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        x = np.array([[float(row[c]) for c in self.feature_cols]], dtype=np.float64)
        pred_qs = [float(np.clip(m.booster_.predict(x)[0], 0.0, 1.0)) for m in self._q_models]

        extract_ms = float(row.get("extract_ms", 1.5))
        lat1 = self._base_lat_ms[0] * cost.lat_scale[0]
        e1 = cost.energy_j[0]

        # Action 0: Accept Tier 1 (no extra inference)
        u0 = compute_utility(pred_qs[0], lat1 + extract_ms, e1, cfg)
        # Action 1: Escalate to Tier 2 (pays L1 + L2 and E1 + E2)
        u1 = compute_utility(
            pred_qs[1],
            lat1 + self._base_lat_ms[1] * cost.lat_scale[1] + extract_ms,
            e1 + cost.energy_j[1],
            cfg,
        )
        # Action 2: Escalate to Tier 3 (pays L1 + L3 and E1 + E3)
        u2 = compute_utility(
            pred_qs[2],
            lat1 + self._base_lat_ms[2] * cost.lat_scale[2] + extract_ms,
            e1 + cost.energy_j[2],
            cfg,
        )

        tier = int(np.argmax([u0, u1, u2]))
        return PolicyDecision(
            final_tier=tier,
            cascaded=(tier > 0),
            decide_ms=(time.perf_counter() - t0) * 1000.0,
        )
