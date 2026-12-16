"""Month 5: Generate Publication-Ready 300-DPI Figures for Thesis & Paper.

Reads verified Month 2, Month 3, Month 4, and Month 5 result files and outputs:
  1. results/figures/fig1_pareto_frontiers.png
  2. results/figures/fig2_complexity_correlations.png
  3. results/figures/fig3_nonstationary_phases.png
  4. results/figures/fig4_live_e2e_domain_shift.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path("results/figures")


def plot_fig1_pareto() -> None:
    src = Path("results/full5000_month3_pareto_summary.csv")
    df = pd.read_csv(src if src.exists() else "results/month3_pareto_summary.csv")
    bal = df[df["operating_point"] == "balanced"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    regime_colors = {"low": "#1f77b4", "medium": "#ff7f0e", "high": "#d62728"}
    markers = {
        "Oracle_UpperBound": "*",
        "E1_Fixed_T1_yolo11s": "o",
        "E2b_Fixed_T2_yolo11m": "s",
        "E2_Fixed_T3_yolo11x": "^",
        "E3_Rule_Joint": "D",
        "E4_Supervised_PreRoute": "P",
        "Content_Only_Cascade": "X",
    }
    show_policies = list(markers.keys())

    for regime in ("low", "medium", "high"):
        sub = bal[(bal["regime"] == regime) & (bal["policy"].isin(show_policies))]
        c = regime_colors[regime]
        for _, r in sub.iterrows():
            m = markers[r["policy"]]
            sz = 140 if r["policy"] == "Oracle_UpperBound" else 75
            axes[0].scatter(r["lat_mean_ms"], r["f1_mean"], c=c, marker=m, s=sz, alpha=0.88, edgecolors="k", linewidths=0.5)
            axes[1].scatter(r["energy_j"], r["f1_mean"], c=c, marker=m, s=sz, alpha=0.88, edgecolors="k", linewidths=0.5)

    # Legend for policies (shapes) and regimes (colors)
    for pol, m in markers.items():
        axes[0].scatter([], [], c="gray", marker=m, s=65, edgecolors="k", label=pol.replace("_", " "))
    for reg, c in regime_colors.items():
        axes[1].scatter([], [], c=c, marker="o", s=65, edgecolors="k", label=f"{reg.capitalize()} Contention")

    axes[0].set_title("Accuracy vs. Mean End-to-End Latency", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean End-to-End Latency (ms) [incl. overhead]")
    axes[0].set_ylabel("Mean Frame F1@50")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_title("Accuracy vs. GPU Energy per Frame", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean GPU Energy per Frame (Joules)")
    axes[1].set_ylabel("Mean Frame F1@50")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Multi-Tier Adaptive Selection Trade-Offs Across Contention Regimes (5-Seed Mean)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pareto_frontiers.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_correlations() -> None:
    src = Path("results/full5000_complexity_correlation.json")
    path = src if src.exists() else Path("results/month2_complexity_correlation.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    pre = data["pre_inference_spearman"]
    post = data["post_tier1_spearman"]

    labels = []
    rho_q1 = []
    rho_gain = []
    groups = []

    for k, v in pre.items():
        if k in ("aspect_ratio", "log_pixel_area"):
            continue
        labels.append(f"[Pre] {k}")
        rho_q1.append(v["q_t1"]["rho"])
        rho_gain.append(v["gain_t3_vs_t1"]["rho"])
        groups.append("pre")

    for k, v in post.items():
        labels.append(f"[Post-T1] {k}")
        rho_q1.append(v["q_t1"]["rho"])
        rho_gain.append(v["gain_t3_vs_t1"]["rho"])
        groups.append("post")

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    ax.barh(y - 0.18, rho_q1, height=0.35, label=r"Spearman $\rho$ with Tier-1 Quality ($Q_1$)", color="#2b5c8f")
    ax.barh(y + 0.18, rho_gain, height=0.35, label=r"Spearman $\rho$ with Escalation Gain ($Q_3 - Q_1$)", color="#e07b39")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Spearman Rank Correlation (COCO val2017, n=5,000)")
    ax.set_title("Pre-Inference (Zero-DNN) vs. Post-Tier-1 Complexity Signal Strength", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_complexity_correlations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_nonstationary() -> None:
    src = Path("results/full5000_month4_bandit_summary.csv")
    df = pd.read_csv(src if src.exists() else "results/month4_bandit_summary.csv")
    keep = [
        "Oracle_UpperBound",
        "E3_Rule_Joint",
        "E4_Supervised_LiveCost",
        "E5a_LinUCB_Full",
        "E4_Supervised_StaleCost",
        "E5a_DLinUCB_Audit10pct",
        "E2_Fixed_T3",
    ]
    sub = df[df["policy"].isin(keep)].set_index("policy").loc[keep]

    phases = ["Phase 1:\nLow", "Phase 2:\nUnseen Spike", "Phase 3:\nMedium", "Phase 4:\nHigh"]
    cols = ["u_phase1_low", "u_phase2_unseen_spike", "u_phase3_medium", "u_phase4_high"]
    x = np.arange(len(phases))

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    for pol in keep:
        vals = [float(sub.loc[pol, c]) for c in cols]
        ls = "--" if pol == "Oracle_UpperBound" else "-"
        lw = 2.4 if pol in ("Oracle_UpperBound", "E5a_LinUCB_Full", "E4_Supervised_LiveCost") else 1.6
        ax.plot(x, vals, marker="o", linestyle=ls, linewidth=lw, label=pol.replace("_", " "))

    ax.axhline(0.0, color="black", linewidth=0.7, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=9.5)
    ax.set_ylabel("Mean Per-Phase Multi-Objective Utility")
    ax.set_title("Policy Adaptation Across Non-Stationary & Unseen Contention Phases (5-Seed Mean)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_nonstationary_phases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_live_e2e() -> None:
    e2e = json.loads(Path("results/month5_live_e2e_summary.json").read_text(encoding="utf-8"))["results"]
    shift = json.loads(Path("results/month5_domain_shift_summary.json").read_text(encoding="utf-8"))["results"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Panel A: Live E2E GPU Energy/Frame under Low vs High Contention
    e2e_df = pd.DataFrame(e2e)
    pols = ["E1_Fixed_T1_yolo11s", "E2b_Fixed_T2_yolo11m", "E2_Fixed_T3_yolo11x", "E3_Rule_Joint", "E4_Supervised_PreRoute", "E5a_LinUCB_Online"]
    short = ["E1\n(11s)", "E2b\n(11m)", "E2\n(11x)", "E3\n(Rule)", "E4\n(LGBM)", "E5a\n(LinUCB)"]
    x = np.arange(len(pols))
    low_e = [float(e2e_df[(e2e_df["policy"] == p) & (e2e_df["contention"] == "low")]["gpu_energy_per_frame_j"].iloc[0]) for p in pols]
    high_e = [float(e2e_df[(e2e_df["policy"] == p) & (e2e_df["contention"] == "high")]["gpu_energy_per_frame_j"].iloc[0]) for p in pols]

    axes[0].bar(x - 0.18, low_e, width=0.35, label="Live Low Contention", color="#2b8cbe")
    axes[0].bar(x + 0.18, high_e, width=0.35, label="Live High Contention", color="#e34a33")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=8.5)
    axes[0].set_ylabel("Live NVML GPU Energy / Frame (J)")
    axes[0].set_title("Live RTX 3050 End-to-End Energy Under Contention", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8.5)

    # Panel B: Zero-Shot Unseen Domain Shift mAP@50:95
    s_df = pd.DataFrame(shift)
    shifts = ["clean", "low_light", "motion_blur", "fog_haze"]
    xs = np.arange(len(shifts))
    for pname, label, marker in (
        ("E1_Fixed_T1_yolo11s", "E1 Fixed T1 (yolo11s)", "o"),
        ("E2_Fixed_T3_yolo11x", "E2 Fixed T3 (yolo11x)", "^"),
        ("E3_Rule_Joint", "E3 Rule-Joint", "D"),
        ("E4_Supervised_PreRoute", "E4 Supervised PreRoute", "P"),
    ):
        vals = [
            float(s_df[(s_df["policy"] == pname) & (s_df["domain_shift"] == sh)]["coco_metrics"].iloc[0]["mAP_50_95"])
            for sh in shifts
        ]
        axes[1].plot(xs, vals, marker=marker, linewidth=2.0, label=label)

    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["Clean", "Low-Light", "Motion Blur", "Fog / Haze"], fontsize=9)
    axes[1].set_ylabel("Live COCO mAP@50:95 (Zero-Shot)")
    axes[1].set_title("Zero-Shot Generalization to Unseen Visual Degradations", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_live_e2e_domain_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_pareto()
    plot_fig2_correlations()
    plot_fig3_nonstationary()
    plot_fig4_live_e2e()
    print(f"Generated 4 publication-ready 300-DPI figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
