# Resource-Aware Adaptive Inference for Edge Intelligence Using Dynamic Model Selection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](pyproject.toml)
[![PyTorch CUDA 12.4](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-ee4c2c.svg)](pyproject.toml)

M.Tech CSE Research Project & Reproducible Benchmark Suite:  
***Contention- and Content-Aware Dynamic Model Selection for Multi-Tier Edge Object Detection: A Comparative Study of Supervised Routing, Cascading, and Contextual Bandits***

- **Full Research Manuscript Draft:** [docs/paper_draft.md](docs/paper_draft.md)
- **Chronological Experiment Log:** [docs/experiment_log.md](docs/experiment_log.md)

---

## System Architecture

```mermaid
flowchart LR
    Input["Incoming Frame x_t"] --> PreAna["1. Pre-Inference Analyzer\n(CPU, 1.58 ms mean)\n12 Zero-DNN Visual Features"]
    HW["RTX 3050 + Host"] --> ResMon["2. Async Resource Monitor\n(20 Hz Thread, 0.0005 ms read)\nNVML GPU Util, VRAM, Power, psutil"]
    PreAna --> DecEng["3. Adaptive Decision Engine\nRule / LightGBM / LinUCB"]
    ResMon --> DecEng
    DecEng --> T1["Tier 1: yolo11s (FP16)"]
    DecEng --> T2["Tier 2: yolo11m (FP16)"]
    DecEng --> T3["Tier 3: yolo11x (FP16)"]
    T1 & T2 & T3 --> Eval["4. Evaluator & NVML Energy Integrator\nCOCO mAP, Latency P95, GPU J/frame"]
```

---

## Headline Empirical Results (NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM)

All three detector tiers (`yolo11s`, `yolo11m`, `yolo11x`) remain **simultaneously resident in VRAM** (`391–637 MB` peak PyTorch allocated out of `4096 MB`), avoiding per-frame model swapping. All latencies strictly include pre-analysis, policy decision, and synchronized GPU inference.

### Live End-to-End GPU Validation (100 Held-Out COCO `val2017` Images)

| Policy | Live Low: `mAP@50:95` / Lat / P95 / Energy | Live High: `mAP@50:95` / Lat / P95 / Energy |
| :--- | :---: | :---: |
| `E1_Fixed_T1 (yolo11s)` | `0.5505` / `53.4 ms` / `197.5 ms` / `0.772 J` | `0.5505` / `70.8 ms` / `118.7 ms` / `1.369 J` |
| `E2b_Fixed_T2 (yolo11m)` | `0.6073` / `47.4 ms` / `112.6 ms` / `0.759 J` | `0.6073` / `161.7 ms` / `270.7 ms` / `3.213 J` |
| `E2_Fixed_T3 (yolo11x)` | `0.6039` / `69.2 ms` / `179.3 ms` / `1.292 J` | `0.6039` / `248.0 ms` / `395.6 ms` / `5.373 J` |
| `E3_Rule_Joint` | `0.6025` / `33.7 ms` / `51.5 ms` / `0.575 J` | `0.5662` / `172.5 ms` / `259.4 ms` / `3.464 J` |
| **`E4_Supervised_PreRoute`** | **`0.5913` / `29.7 ms` / `37.4 ms` / `0.454 J`** | **`0.5564` / `110.2 ms` / `152.1 ms` / `2.215 J`** |
| `E5a_LinUCB_Online` | `0.5530` / `31.5 ms` / `53.4 ms` / `0.457 J` | `0.5910` / `156.3 ms` / `244.7 ms` / `3.136 J` |

- **2.33× faster** and **64.8% lower GPU energy** than static `yolo11x` under live low contention while retaining **97.9%** of its `mAP@50:95`.
- **2.25× faster** and **58.8% lower GPU energy** under live high contention; **47–59% energy savings** across zero-shot unseen visual shifts (`low_light`, `motion_blur`, `fog_haze`).
- **Key Negative/Parsimony Findings:** Contention-blind cascading collapses under high load (`291.1 ms`, `3.93 J`), unconditional 10% online teacher auditing backfires during spikes, and full Deep RL is not justified over live-telemetry supervised/bandit routing.

### Publication Figures (`results/figures/`, 300 DPI)
| Pareto Frontiers (Month 3) | Complexity Correlations (Month 2) |
| :---: | :---: |
| ![Pareto Frontiers](results/figures/fig1_pareto_frontiers.png) | ![Complexity Correlations](results/figures/fig2_complexity_correlations.png) |
| **Non-Stationary Spike Adaptation (Month 4)** | **Live E2E & Zero-Shot Domain Shift (Month 5)** |
| ![Non-Stationary Phases](results/figures/fig3_nonstationary_phases.png) | ![Live E2E & Domain Shift](results/figures/fig4_live_e2e_domain_shift.png) |

---

## Reproducing All Experiments

```powershell
# 1. Install pinned environment (Python 3.11 + PyTorch CUDA 12.4)
uv sync --extra dev

# 2. Verify all 23 unit tests
uv run --offline pytest -v

# 3. Month 1: Hardware manifest, tier benchmarks, and COCO val2017 baseline
uv run --offline python scripts/check_hardware.py
uv run --offline python scripts/benchmark_tiers.py --config configs/tiers.yaml
uv run python scripts/download_coco_val.py --data-dir data/coco
uv run --offline python scripts/eval_coco_tiers.py --config configs/tiers.yaml --max-images 500

# 4. Month 2: Pre-inference complexity correlation & contention verification
uv run --offline python scripts/analyze_complexity_correlation.py
uv run --offline python scripts/verify_contention.py --iters 60

# 5. Month 3: Contention cost profiling & 5-seed E1-E4 + Oracle Pareto study
uv run --offline python scripts/profile_tiers_under_contention.py --iters 40
uv run --offline python scripts/eval_month3_policies.py

# 6. Month 4: Non-stationary unseen-spike bandit evaluation
uv run --offline python scripts/eval_month4_bandits.py

# 7. Month 5: Live VRAM-resident end-to-end GPU & domain-shift benchmarks + 300-DPI plots
uv run --offline python scripts/eval_month5_live_e2e.py --eval-images 100
uv run --offline python scripts/plot_results.py
```

---

## Citation

See [CITATION.cff](CITATION.cff) or cite as:

```bibtex
@software{biswas2026adaptive_edge_ai,
  author  = {Biswas, Soham},
  title   = {Resource-Aware Adaptive Inference for Edge Intelligence Using Dynamic Model Selection},
  year    = {2026},
  url     = {https://github.com/SohamBiswas-09/EdgeAI},
  version = {1.0.0}
}
```
