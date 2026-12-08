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
