# Experiment Log

Chronological record of verified hardware telemetry, benchmark results, and data-driven design decisions.

## Hardware Environment
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4095.5 MB VRAM, 16 SMs, Compute Capability 8.6, 72.7 W enforced power cap)
- **CPU / RAM:** 8 physical / 16 logical cores, 15.42 GB RAM, Windows 10/11
- **Stack:** Python 3.11.15 (`uv`), PyTorch `2.6.0+cu124`, Ultralytics `8.4.230`, `nvidia-ml-py 13.615.71`, `pycocotools 2.0.11`
- **Async Monitor Overhead:** `0.00047 ms` mean / `0.00060 ms` P95 (20 Hz background NVML + `psutil` thread)

---

## Month 1 — Tier Selection, VRAM Residency & COCO `val2017` Baselines (`v0.1-month1-baselines`)

### 1.1 Wide Tier-Spread Audit (6 Candidates, FP16, 150 iters)
- `yolo11n@320` (27.70 ms, 0.394 J) and `yolo11n@640` (26.45 ms, 0.395 J) were launch/CPU-overhead-bound on batch-1 PyTorch eager mode—**no faster** than `yolo11s@640` (24.01 ms, 0.424 J) while giving up 7.5 COCO mAP points.
- **Design Pivot:** Locked the 3-tier bank to **Option B (`yolo11s` / `yolo11m` / `yolo11x` at 640×640, FP16)** for a steep latency and energy staircase (`23.98 ms -> 53.30 ms -> 101.84 ms`; `0.422 J -> 1.069 J -> 2.181 J`).
- **Simultaneous 3-Tier VRAM Residency:** 201.6 MB weights, 438.2 MB peak allocated, 522.0 MB peak reserved (12.7% of 4096 MB VRAM) — all 3 models remain VRAM-resident with zero per-frame model swapping.

### 1.2 COCO `val2017` 500-Image Static Baseline (`seed=42`)
| Tier | Model | `mAP@50:95` | `mAP@50` | `AP_small` | `AP_large` | Mean Frame F1@50 | P50 / Mean / P95 Latency (ms) | GPU Energy / Frame (J) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 | `yolo11s` | 0.5003 | 0.6661 | 0.2912 | 0.6978 | 0.7073 | 38.0 / 48.2 / 80.5 | 0.936 |
| Tier 2 | `yolo11m` | 0.5416 | 0.7114 | 0.3657 | 0.7400 | 0.7437 | 46.0 / 53.0 / 86.9 | 1.005 |
| Tier 3 | `yolo11x` | 0.5709 | 0.7363 | 0.4039 | 0.7447 | 0.7644 | 69.4 / 82.8 / 206.4 | 1.716 |

- **Key Finding:** Large-object AP nearly saturates at Tier 2 (`0.740` vs `0.745`), whereas **small-object AP** gains **+11.3 points** (`0.291 -> 0.404`) from Tier 1 to Tier 3.

---

## Month 2 — Pre-Inference Complexity & Contention Harness (`v0.2-month2-complexity-contention`)

### 2.1 Zero-DNN Pre-Inference Analyzer (`128×96`, `INTER_LINEAR`)
- **Measured CPU Overhead:** `1.58 ms` mean | `1.44 ms` P50 | `2.05 ms` P95 (~3.3% of Tier-1 latency).
- **Escalation Opportunity (500 COCO images):** On **54.0%** of frames, Tier 1 is within `0.01` F1@50 of Tier 3; on **29.8%** of frames, Tier 3 gains $\ge +0.10$ F1@50.
- **Pre-Inference vs. Post-Tier-1 Signal Strength:**
  - Pre-inference features show statistically significant ($p < 0.001$) moderate correlation (`sobel_std`: $\rho(Q_1)=-0.238$, `sobel_mean`: $\rho(Q_1)=-0.217$, `laplacian_var`: $\rho(\text{gain}_{T3})=+0.114$).
  - Post-Tier-1 cascade features are >2× stronger (`t1_conf_mean`: $\rho(Q_1)=+0.582$, $\rho(\text{gain}_{T3})=-0.210$; `t1_conf_min`: $\rho(Q_1)=+0.496$, $\rho(\text{gain}_{T3})=-0.210$).

### 2.2 Controlled GPU/CPU Contention Verification (`yolo11s`, 60 timed iters)
| Contention Profile | Mean Latency (ms) | P95 Latency (ms) | Mean GPU Util (%) | Mean GPU Power (W) |
| :--- | :---: | :---: | :---: | :---: |
| `low` | 37.71 | 55.22 | 43.1% | 15.71 W |
| `medium` | 43.17 | 57.28 | 63.2% | 17.04 W |
| `high` | 74.63 | 94.45 | 87.7% | 19.63 W |

---

## Month 3 — Contention Cost Profiling & 5-Seed Policy Evaluation (`v0.3-month3-routing-policies`)

### 3.1 Measured Per-Tier Contention Scaling (RTX 3050, 40 timed iters each)
| Tier | Low Latency / Energy | Medium Latency / Energy | High Latency / Energy |
| :--- | :---: | :---: | :---: |
| `yolo11s` (T1) | 28.73 ms / 0.432 J | 40.62 ms / 0.773 J (1.41×) | 92.24 ms / 1.745 J (3.21×) |
| `yolo11m` (T2) | 31.51 ms / 0.579 J | 48.59 ms / 0.916 J (1.54×) | 97.32 ms / 2.039 J (3.09×) |
| `yolo11x` (T3) | 75.18 ms / 1.633 J | 88.33 ms / 1.980 J (1.17×) | 206.69 ms / 4.696 J (2.75×) |

### 3.2 Key 5-Seed Balanced Operating Point Findings (`results/month3_pareto_summary.csv`)
- **Contention-Blind Cascading Fails Under Load:** `Content_Only_Cascade` (NoScope/AppealNet-style) incurs double-execution latency ($L_1 + L_k$), reaching `95.1 ms` (26.0% SLO violations) under `low` contention and collapsing to **`291.1 ms` mean / `718.6 ms` P95 / `3.93 J` / `U = -0.8687`** under `high` contention (worse than static `yolo11x`).
- **Resource-Aware Policies Protect Latency & Energy Under Contention:** Under `high` contention, `Resource_Only`, `E3_Rule_Joint`, `E4_Supervised_PreRoute`, and `E4_Supervised_HybridCascade` automatically route 97–100% of frames to Tier 1, cutting energy by **63%** (`4.70 J -> 1.75 J`) and latency by **~28%** (`231.5 ms -> 163–166 ms`) vs. static `yolo11x`.
- **Honest Overhead & Predictability Audit:** Switching LightGBM to C++ `booster_.predict()` cut ~3.1 ms/frame of sklearn wrapper overhead. `E4_Supervised_PreRoute` consistently beat `Random_Stratified` on Frame F1 (`+0.0029` low, `+0.0055` medium) and beat static `yolo11s` and `yolo11x` on utility, while leaving a substantial gap to the Offline Oracle (`U = +0.4214` vs. `+0.3708` in low)—motivating larger training splits (full 5,000 COCO images) and online contextual bandits (Month 4).

---

## Month 4 — Online Contextual Bandits & Non-Stationary Contention Audit (`v0.4-month4-bandit-adaptation`)

### 4.1 1,200-Frame Non-Stationary Stream (4 Phases: `low` → `unseen_severe_spike` → `medium` → `high`, 5-Seed Mean)
| Policy | Mean Utility | Cum. Regret | Unseen Spike Utility | Mean F1 | Mean Lat (ms) | Mean Energy (J) | Decide (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Oracle_UpperBound` | `+0.2306` | `0.0` | `+0.1114` | `0.7678` | `92.5` | `1.353` | `0.000` |
| `E1_Fixed_T1` | `+0.1544` | `91.5` | `+0.0508` | `0.7117` | `100.6` | `1.225` | `0.000` |
| `E3_Rule_Joint` | `+0.1530` | `93.2` | `+0.0462` | `0.7174` | `103.2` | `1.262` | `0.001` |
| `E4_Supervised_LiveCost` | `+0.1479` | `99.3` | `+0.0453` | `0.7166` | `105.0` | `1.263` | `0.326` |
| `E5a_LinUCB_Full` | `+0.1401` | `108.7` | `+0.0061` | `0.7280` | `107.7` | `1.368` | `0.050` |
| `E5a_DLinUCB_Full` | `+0.1349` | `114.8` | `-0.0130` | `0.7292` | `108.7` | `1.395` | `0.044` |
| `E2b_Fixed_T2` | `+0.1197` | `133.2` | `-0.0712` | `0.7413` | `113.6` | `1.521` | `0.000` |
| `E4_Supervised_StaleCost` | `+0.1187` | `134.3` | `-0.0425` | `0.7245` | `111.4` | `1.391` | `0.340` |
| `E5a_DLinUCB_Audit10pct` | `+0.0316` | `238.8` | `-0.1616` | `0.7321` | `126.1` | `1.760` | `0.057` |
| `E2_Fixed_T3` | `-0.2911` | `626.1` | `-0.9881` | `0.7627` | `176.9` | `3.427` | `0.000` |

### 4.2 Key Month 4 Empirical Findings & RL Feasibility Verdict
1. **Online Bandits Beat Stale Offline Models with 7× Lower Overhead:** `E5a_LinUCB_Full` (`U=+0.1401`, `Dec=0.050 ms`) outperforms `E4_Supervised_StaleCost` (`U=+0.1187`) and static `yolo11m`/`yolo11x` while raising F1 over `E1` by `+0.0163`.
2. **Live Telemetry Beats Cold-Start Exploration:** When live NVML contention telemetry is available, `E3_Rule_Joint` (`+0.1530`) and `E4_Supervised_LiveCost` (`+0.1479`) adapt instantaneously on frame 1 of an unseen spike without paying bandit exploration regret.
3. **Unconditional Online Teacher Auditing Hurts Under Contention:** Running 10% Tier-3 audits during the unseen severe spike (`E5a_DLinUCB_Audit10pct`, `U=+0.0316`) adds `+17.4 ms` and `+0.365 J/frame`, demonstrating that online auditing must be contention-gated (executed only during idle/low load).
4. **RL Feasibility Verdict:** Full Deep RL (`PPO`/`DQN`) is **not justified** for per-frame model selection here—even sample-efficient linear bandits incur noticeable exploration regret over 300-frame shifts, and there is no multi-step MDP state coupling that justifies Deep RL's sample complexity.

---

## Month 5 — Live End-to-End GPU Validation, Domain Shift & Publication Figures (`v0.5-month5-full-eval`)

### 5.1 Live VRAM-Resident 3-Tier End-to-End Validation (100 Held-Out COCO `val2017` Images, RTX 3050)
All 3 tiers (`yolo11s`, `yolo11m`, `yolo11x`) remained simultaneously resident in VRAM (`391–637 MB` peak PyTorch allocated out of `4096 MB`). All latencies include pre-analysis + policy decision + synchronized GPU inference.

| Policy | Low Contention: `mAP@50:95` / Lat / Energy / Mix | High Contention: `mAP@50:95` / Lat / Energy / Mix |
| :--- | :---: | :---: |
| `E1_Fixed_T1 (yolo11s)` | `0.5505` / `53.4 ms` / `0.772 J` / `[100/0/0]` | `0.5505` / `70.8 ms` / `1.369 J` / `[100/0/0]` |
| `E2b_Fixed_T2 (yolo11m)` | `0.6073` / `47.4 ms` / `0.759 J` / `[0/100/0]` | `0.6073` / `161.7 ms` / `3.213 J` / `[0/100/0]` |
| `E2_Fixed_T3 (yolo11x)` | `0.6039` / `69.2 ms` / `1.292 J` / `[0/0/100]` | `0.6039` / `248.0 ms` / `5.373 J` / `[0/0/100]` |
| `E3_Rule_Joint` | `0.6025` / `33.7 ms` / `0.575 J` / `[9/91/0]` | `0.5662` / `172.5 ms` / `3.464 J` / `[70/30/0]` |
| `E4_Supervised_PreRoute` | **`0.5913` / `29.7 ms` / `0.454 J` / `[56/44/0]`** | **`0.5564` / `110.2 ms` / `2.215 J` / `[98/2/0]`** |
| `E5a_LinUCB_Online` | `0.5530` / `31.5 ms` / `0.457 J` / `[92/1/7]` | `0.5910` / `156.3 ms` / `3.136 J` / `[50/47/3]` |

### 5.2 Zero-Shot Generalization Under Unseen Visual Domain Shifts (100 Held-Out Images, Live Low Contention)
| Domain Shift | `E1 (yolo11s)` mAP / E | `E2 (yolo11x)` mAP / E | `E3_Rule_Joint` mAP / E | `E4_Supervised_PreRoute` mAP / E |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | `0.5505` / `0.498 J` | `0.6039` / `1.307 J` | `0.6073` / `0.994 J` | `0.5921` / `0.815 J` |
| `low_light` | `0.4333` / `0.700 J` | `0.5000` / `1.415 J` | `0.4674` / `0.746 J` | `0.4390` / `0.731 J` |
| `motion_blur` | `0.3372` / `0.613 J` | `0.4349` / `1.669 J` | `0.3877` / `0.742 J` | `0.3658` / `1.045 J` |
| `fog_haze` | `0.5642` / `0.669 J` | `0.6089` / `1.801 J` | `0.6002` / `0.770 J` | `0.5914` / `0.739 J` |

### 5.3 Publication Figures Generated (`results/figures/`, 300 DPI)
- `fig1_pareto_frontiers.png` — Accuracy–Latency & Accuracy–Energy Pareto frontiers across contention regimes
- `fig2_complexity_correlations.png` — Pre-inference vs. Post-Tier-1 Spearman rank correlations
- `fig3_nonstationary_phases.png` — Per-phase utility across `low` → `unseen_severe_spike` → `medium` → `high`
- `fig4_live_e2e_domain_shift.png` — Live RTX 3050 energy under contention + zero-shot visual domain shift mAP

---

## v1.1 Extension — Full Official 5,000-Image COCO `val2017` Scale-Up & IEEEtran LaTeX (`v1.1-full-coco5000-ieee-latex`)

### Full 5,000-Image Static Baseline (RTX 3050 Boost Clocks ~1950 MHz, FP16)
| Tier | Model | `mAP@50:95` | `mAP@50` | `AP_small` | `AP_large` | Mean/P95 Lat (ms) | GPU Energy (J/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 | `yolo11s` | 0.4564 | 0.6230 | 0.2782 | 0.6252 | 23.9 / 30.4 | 0.547 |
| Tier 2 | `yolo11m` | 0.5058 | 0.6728 | 0.3341 | 0.6639 | 26.7 / 39.0 | 1.343 (2.46×) |
| Tier 3 | `yolo11x` | 0.5355 | 0.7031 | 0.3689 | 0.6916 | 35.3 / 45.2 | 2.431 (4.45×) |

- **Pre-Inference Overhead ($n=5,000$):** `0.95 ms` mean / `1.21 ms` P95 (`under_2ms_p95: true`).
- **5-Seed Contention Study ($n=5,000$):** Confirmed `Content_Only_Cascade` collapses under `high` contention (65.0% SLO violations, `U = -0.1111`), while resource-aware policies hold SLO violations to `3.9–5.6%` and cut GPU energy by 61–63%.
- **5-Seed Non-Stationary Bandit Study ($n=5,000$):** `E3_Rule_Joint` (`+0.3227`) topped non-Oracle utility; `E5a_DLinUCB_Full` (`+0.3179`, `0.034 ms`) beat stationary `E5a_LinUCB_Full` (`+0.3169`) and stale `E4` (`+0.3106`).
- **IEEEtran LaTeX Package:** Added `paper/main.tex`, `paper/references.bib` (17 verified BibTeX entries), and regenerated all 300-DPI figures from the full 5,000-image results.
