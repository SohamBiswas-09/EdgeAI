"""Core utility formulation, cost model, and feature schema for model selection policies."""

from __future__ import annotations

from dataclasses import dataclass

# Strictly zero-DNN pre-inference visual complexity columns (no ground-truth leakage).
PRE_INFERENCE_COLS: tuple[str, ...] = (
    "edge_density",
    "sobel_mean",
    "sobel_std",
    "laplacian_var",
    "shannon_entropy",
    "brightness_mean",
    "contrast_std",
    "grid_edge_std",
    "grid_active_ratio",
    "aspect_ratio",
    "log_pixel_area",
)

# Observable ONLY after executing Tier 1 (used exclusively by cascade policies).
POST_TIER1_COLS: tuple[str, ...] = (
    "t1_num_pred",
    "t1_conf_mean",
    "t1_conf_min",
    "t1_conf_std",
    "t1_small_box_ratio",
)

# Observable hardware resource state columns.
RESOURCE_COLS: tuple[str, ...] = (
    "gpu_util_pct",
    "cpu_util_pct",
    "vram_free_ratio",
    "latency_slo_ms",
)


@dataclass(frozen=True)
class UtilityConfig:
    """Multi-objective scalarized utility with optional Lagrangian SLO hinge penalty."""

    alpha: float = 0.60            # Weight on prediction quality Q(t) in [0, 1]
    beta: float = 0.25             # Weight on normalized latency L(t) / L_slo
    gamma: float = 0.15            # Weight on normalized energy E(t) / E_ref
    latency_slo_ms: float = 100.0  # Target latency SLO L_max (ms)
    energy_ref_j: float = 1.72     # Reference heavyweight energy per frame (J)
    slo_penalty_lambda: float = 0.35  # Hinge penalty weight when L_total > L_slo


@dataclass(frozen=True)
class ContentionCostModel:
    """Measured per-tier latency multiplier and GPU energy/frame for a contention regime."""

    regime: str
    gpu_util_pct: float
    cpu_util_pct: float
    vram_free_ratio: float
    lat_scale: tuple[float, float, float]       # Multipliers for (T1, T2, T3) vs low
    energy_j: tuple[float, float, float]        # Measured J/frame for (T1, T2, T3)


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of executing a selection policy on a single frame."""

    final_tier: int          # 0=Tier1 (yolo11s), 1=Tier2 (yolo11m), 2=Tier3 (yolo11x)
    cascaded: bool           # True if Tier 1 ran first and escalated to Tier 2/3
    decide_ms: float         # Measured policy decision latency (ms)


def compute_utility(
    quality: float,
    total_latency_ms: float,
    total_energy_j: float,
    cfg: UtilityConfig,
) -> float:
    """Compute normalized accuracy-latency-energy utility with SLO hinge penalty."""
    norm_lat = total_latency_ms / max(1e-6, cfg.latency_slo_ms)
    norm_energy = total_energy_j / max(1e-6, cfg.energy_ref_j)
    slo_excess = max(0.0, (total_latency_ms - cfg.latency_slo_ms) / max(1e-6, cfg.latency_slo_ms))
    return (
        cfg.alpha * quality
        - cfg.beta * norm_lat
        - cfg.gamma * norm_energy
        - cfg.slo_penalty_lambda * slo_excess
    )
