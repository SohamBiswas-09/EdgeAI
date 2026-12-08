"""Strategy 4a (E5a): Online Contextual Bandits (LinUCB & Discounted LinUCB).

Implements disjoint linear upper-confidence-bound contextual bandits with O(d^2)
Sherman-Morrison updates (<0.2 ms/frame) for online adaptation under shifting or
unseen hardware contention regimes.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import PRE_INFERENCE_COLS, ContentionCostModel, PolicyDecision, UtilityConfig


def extract_bandit_context(
    row: dict[str, Any],
    cost: ContentionCostModel,
    cfg: UtilityConfig,
    ema_latency_ms: float,
) -> np.ndarray:
    """Build compact, bounded, leak-free context vector x_t in R^d."""
    # Use core normalized pre-inference features + live hardware state + bias
    feats = [
        1.0,  # bias term
        float(row["edge_density"]),
        float(row["sobel_mean"]),
        float(row["sobel_std"]),
        float(row["laplacian_var"]) / 10.0,
        float(row["shannon_entropy"]) / 6.0,
        float(row["brightness_mean"]),
        float(row["contrast_std"]),
        float(row["grid_active_ratio"]),
        float(cost.gpu_util_pct) / 100.0,
        float(cost.cpu_util_pct) / 100.0,
        min(3.0, ema_latency_ms / max(1.0, cfg.latency_slo_ms)),
    ]
    return np.asarray(feats, dtype=np.float64)


class LinUCBPolicy:
    """Disjoint LinUCB contextual bandit with exact O(d^2) Sherman-Morrison updates."""

    def __init__(
        self,
        num_arms: int = 3,
        context_dim: int = 12,
        alpha_ucb: float = 0.25,
        ridge_lambda: float = 1.0,
        discount_gamma: float = 1.0,
    ) -> None:
        if not (0.0 < discount_gamma <= 1.0):
            raise ValueError("discount_gamma must be in (0, 1].")
        self.num_arms = num_arms
        self.d = context_dim
        self.alpha_ucb = alpha_ucb
        self.ridge_lambda = ridge_lambda
        self.discount_gamma = discount_gamma

        self.A: list[np.ndarray] = [
            np.eye(self.d, dtype=np.float64) * ridge_lambda for _ in range(num_arms)
        ]
        self.A_inv: list[np.ndarray] = [
            np.eye(self.d, dtype=np.float64) / ridge_lambda for _ in range(num_arms)
        ]
        self.b: list[np.ndarray] = [np.zeros(self.d, dtype=np.float64) for _ in range(num_arms)]
        self.ema_latency_ms: float = 50.0
        self._last_context: np.ndarray | None = None

    def decide_from_context(self, x: np.ndarray) -> PolicyDecision:
        t0 = time.perf_counter()
        scores = np.empty(self.num_arms, dtype=np.float64)
        for k in range(self.num_arms):
            theta = self.A_inv[k] @ self.b[k]
            mean_est = float(x @ theta)
            var_term = float(x @ self.A_inv[k] @ x)
            scores[k] = mean_est + self.alpha_ucb * np.sqrt(max(0.0, var_term))

        arm = int(np.argmax(scores))
        self._last_context = x
        return PolicyDecision(
            final_tier=arm, cascaded=False, decide_ms=(time.perf_counter() - t0) * 1000.0
        )

    def decide(
        self, row: dict[str, Any], cost: ContentionCostModel, cfg: UtilityConfig
    ) -> PolicyDecision:
        x = extract_bandit_context(row, cost, cfg, self.ema_latency_ms)
        return self.decide_from_context(x)

    def update(self, arm: int, reward: float, observed_latency_ms: float | None = None, x: np.ndarray | None = None) -> None:
        ctx = self._last_context if x is None else x
        if ctx is None:
            raise RuntimeError("No context available for bandit update.")

        if observed_latency_ms is not None:
            self.ema_latency_ms = 0.85 * self.ema_latency_ms + 0.15 * observed_latency_ms

        if self.discount_gamma < 1.0:
            # Exponential forgetting for non-stationary hardware contention
            g = self.discount_gamma
            reg = (1.0 - g) * self.ridge_lambda * np.eye(self.d, dtype=np.float64)
            self.A[arm] = g * self.A[arm] + reg + np.outer(ctx, ctx)
            self.b[arm] = g * self.b[arm] + reward * ctx
            self.A_inv[arm] = np.linalg.inv(self.A[arm])
        else:
            # Exact O(d^2) Sherman-Morrison rank-1 inverse update
            self.A[arm] += np.outer(ctx, ctx)
            self.b[arm] += reward * ctx
            a_inv = self.A_inv[arm]
            ax = a_inv @ ctx
            denom = 1.0 + float(ctx @ ax)
            self.A_inv[arm] = a_inv - np.outer(ax, ax) / denom


class DiscountedLinUCBPolicy(LinUCBPolicy):
    """Non-stationary Discounted LinUCB (D-LinUCB) for shifting contention regimes."""

    def __init__(
        self,
        num_arms: int = 3,
        context_dim: int = 12,
        alpha_ucb: float = 0.25,
        ridge_lambda: float = 1.0,
        discount_gamma: float = 0.98,
    ) -> None:
        super().__init__(
            num_arms=num_arms,
            context_dim=context_dim,
            alpha_ucb=alpha_ucb,
            ridge_lambda=ridge_lambda,
            discount_gamma=discount_gamma,
        )


__all__ = [
    "PRE_INFERENCE_COLS",
    "extract_bandit_context",
    "LinUCBPolicy",
    "DiscountedLinUCBPolicy",
]
