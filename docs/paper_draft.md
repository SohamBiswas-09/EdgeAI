# Contention- and Content-Aware Dynamic Model Selection for Multi-Tier Edge Object Detection: A Comparative Study of Supervised Routing, Cascading, and Contextual Bandits

**Soham Biswas**  
*Department of Computer Science and Engineering (M.Tech Research Project)*  
Repository: https://github.com/SohamBiswas-09/EdgeAI

---

## Abstract

Deep learning–based object detectors deployed on resource-constrained edge platforms typically rely on a single static model configuration, ignoring both intra-stream scene difficulty and fluctuating hardware contention. While prior work proposes model cascades, lookup-table schedulers, and reinforcement learning (RL) controllers, few studies rigorously compare pre-inference routing, confidence-triggered cascading, supervised cost-sensitive routing, and online contextual bandits on an identical VRAM-resident detector bank while accounting for all monitoring and decision overheads. In this paper, we design, implement, and empirically evaluate a resource-aware adaptive object detection framework over a three-tier Ultralytics YOLO11 model bank (`yolo11s`, `yolo11m`, `yolo11x`) executing simultaneously in VRAM on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) under controlled low, medium, high, and unseen burst contention regimes.

Our experiments on COCO `val2017` and zero-shot visual degradations (low-light, motion blur, fog/haze) yield five concrete empirical findings: (1) FLOPs-based tiering is misleading on batch-1 GPU inference—`yolo11n` is launch-overhead-bound and Pareto-dominated by `yolo11s`; (2) all three selected tiers fit simultaneously in 522 MB peak reserved VRAM (12.7% of 4 GB) with `<0.001 ms` asynchronous NVML read overhead; (3) contention-blind cascading collapses under high load (`291.1 ms` mean latency, `3.93 J/frame`, worse than static `yolo11x`) due to double-execution penalties; (4) in live end-to-end GPU execution, cost-sensitive supervised pre-routing (`E4`) preserves 97.9% of `yolo11x` `mAP@50:95` (`0.5913` vs. `0.6039`) while running 2.33× faster (`29.7 ms` vs. `69.2 ms`) and reducing GPU energy by 64.8% (`0.454 J` vs. `1.292 J/frame`), and cuts energy by 58.8% under live high contention; and (5) while online `LinUCB` bandits (`0.05 ms` overhead) outperform stale offline routers under unseen contention spikes, live-telemetry supervised/rule policies adapt faster without exploration regret, and unconditional online teacher auditing backfires under load—indicating that full Deep RL is unnecessary for per-frame model selection.

**Index Terms:** Edge Intelligence, Adaptive Inference, Dynamic Model Selection, Object Detection, Resource Contention, Contextual Bandits, Energy-Aware Computing.

---

## I. Introduction

Real-time object detection is a foundational workload in autonomous driving, aerial surveillance, and smart-city edge analytics. Conventional deployments execute a single static neural network on every incoming frame. This static design faces an inherent dilemma: provisioning a heavyweight detector wastes latency and battery energy on sparse, easy frames, whereas provisioning a lightweight detector suffers severe accuracy degradation on crowded, small-object, or visually degraded scenes.

Compounding this visual heterogeneity, shared edge compute nodes rarely run object detection in isolation. Co-located workloads—video encoding, tracking, sensor fusion, or OS background services—induce time-varying CPU and GPU contention that can inflate inference latency by 2–3× and cause severe tail-latency (P95) service-level objective (SLO) violations.

This study investigates the falsifiable research question: *Can a resource-aware adaptive inference policy dynamically select among lightweight, medium, and heavyweight object detectors to preserve detection quality while minimizing end-to-end latency and GPU energy consumption under changing hardware contention?* Rather than assuming adaptive superiority or forcing complex deep reinforcement learning (RL) machinery, we conduct a controlled, overhead-inclusive comparative study across static baselines, rule-based policies, contention-blind cascades, cost-sensitive supervised routers, online contextual bandits, and an offline hindsight Oracle.

**Contributions:**
1. **Hardware-Grounded Tier Selection & VRAM Residency Audit:** We empirically demonstrate that batch-1 kernel-launch overhead causes `yolo11n` to be Pareto-dominated by `yolo11s` on a 4 GB RTX 3050 Laptop GPU, motivating a VRAM-resident `{yolo11s, yolo11m, yolo11x}` bank (522 MB peak reserved VRAM).
2. **Pre-Inference vs. Post-Tier-1 Signal Audit:** We quantify the Spearman correlation gap between sub-2 ms zero-DNN visual features and post-Tier-1 confidence features, and show why contention-blind cascading nevertheless fails catastrophically under hardware contention.
3. **Head-to-Head Policy & Online Bandit Evaluation:** Across 5-seed offline contention studies, a 1,200-frame non-stationary unseen-spike stream, and live end-to-end GPU execution (including zero-shot low-light, motion blur, and fog shifts), we establish exact regimes where supervised pre-routing, rule-based adaptation, and `LinUCB` bandits excel—and provide an evidence-backed parsimony verdict against full Deep RL.

---

## II. Related Work

**Dynamic Neural Networks and Early Exiting:** Han et al. [1] survey dynamic networks that adapt depth, width, or routing per input. BranchyNet [2] and MSDNet [3] attach early-exit heads to classification backbones, while LegoDNN [11] scales mobile vision networks at block granularity. However, modifying multi-scale FPN/PAN object detection necks for early exiting requires retraining specialized architectures, whereas multi-tier model selection leverages off-the-shelf detectors directly.

**Cascaded and Content-Aware Video Analytics:** NoScope [4] cascades specialized lightweight filters before heavy detectors on fixed-camera streams, and AppealNet [12] trains a two-head network to offload hard frames to the cloud. Chameleon [5], Reducto [7], and Remix [10] adapt spatial resolution, frame filtering, or per-region model partitioning to visual content. These approaches primarily optimize for content variation or network bandwidth rather than single-device GPU/CPU contention.

**Resource- and Contention-Aware Edge Inference:** DeepDecision [6] and CASVA [13] optimize edge-cloud offloading and streaming configurations under dynamic network conditions. ALERT [8] selects model/power configurations via offline profiling tables to meet energy and timeliness constraints, ApproxDet [9] adapts multi-branch object detection to both content and mobile contention, and AxiomVision [14] applies continual online learning for perspective-aware visual model selection. Our work complements this literature by rigorously isolating *pre-inference routing vs. cascading* and *supervised vs. online contextual bandit policies* on an identical VRAM-resident multi-tier detector bank with full overhead accounting and zero-shot visual degradation tests.

---

## III. System Architecture and Mathematical Formulation

### A. Modular Architecture
Our system comprises five decoupled modules implemented in `src/adaptive_edge/`:
1. **Pre-Inference Input Analyzer (`analyzers/complexity.py`):** Operates strictly *before* any neural network on a `128×96` linearly downscaled grayscale frame on CPU, extracting 12 zero-leakage features (Canny edge density, 4×4 grid edge variance/active ratio, Sobel gradient mean/std, log-Laplacian variance, 64-bin Shannon entropy, brightness, contrast, geometry, and optional video frame difference) in `1.58 ms` mean (`1.44 ms` P50).
2. **Asynchronous Resource Monitor (`monitors/resource_monitor.py`):** Polls NVIDIA NVML (`nvidia-ml-py`) and `psutil` in a 20 Hz daemon thread, exposing cached GPU utilization, VRAM, temperature, clock, and power snapshots in `0.00047 ms` mean (`0.00060 ms` P95) and integrating sustained GPU energy via the trapezoidal rule $E = \int P(t)\,dt$.
3. **Adaptive Decision Engine (`policies/`):** Maps observable visual features and live hardware state to tier $a_t \in \{0, 1, 2\}$ (`yolo11s`, `yolo11m`, `yolo11x`).
4. **VRAM-Resident Inference Engine (`inference/engine.py`):** Keeps all three FP16 YOLO11 models simultaneously resident in GPU VRAM, avoiding per-frame model swapping, and times every stage with `torch.cuda.synchronize()`.
5. **Controlled Contention Harness & Evaluator (`contention/`, `evaluation/`):** Injects reproducible duty-cycled FP16 CUDA matmul (~12 MB VRAM) and CPU load threads (`low`, `medium`, `high`, `dynamic_burst`) and computes `pycocotools` COCO mAP plus per-frame class-aware IoU/F1@50 quality.

### B. Multi-Objective Utility and SLO Formulation
For frame $i$ under hardware contention state $c$, selecting tier $k \in \{0, 1, 2\}$ yields quality $Q_k(i) \in [0, 1]$, total end-to-end latency $L_{\text{total}}(k; i, c) = L_{\text{analyze}}(i) + L_{\text{decide}}(i) + L_{\text{infer}}(k; i, c)$, and GPU energy $E_k(c)$. For cascaded escalation ($k > 0$ after executing Tier 0), we honestly charge double execution: $L_{\text{infer}} = L_0 + L_k$ and $E_{\text{total}} = E_0 + E_k$. We define the normalized scalarized utility with a Lagrangian latency-SLO hinge penalty:
$$U(k; i, c) = \alpha\, Q_k(i) - \beta\, \frac{L_{\text{total}}(k; i, c)}{L_{\max}} - \gamma\, \frac{E_k(c)}{E_{\text{ref}}} - \lambda_{\text{slo}} \max\!\left(0,\; \frac{L_{\text{total}}(k; i, c) - L_{\max}}{L_{\max}}\right)$$
where $(\alpha, \beta, \gamma) = (0.70, 0.18, 0.12)$, $L_{\max} = 105\text{ ms}$, $E_{\text{ref}} = 1.72\text{ J}$, and $\lambda_{\text{slo}} = 0.35$ at the balanced operating point.

### C. Selection Policies
- **E1 / E2b / E2:** Fixed static execution of `yolo11s`, `yolo11m`, and `yolo11x`.
- **Resource-Only & Content-Only Cascade:** Ablation baselines isolating hardware-only thresholds vs. NoScope/AppealNet-style Tier-1 confidence escalation.
- **E3 (Rule-Based Joint):** Combines pre-inference gradient/sharpness thresholds with GPU-utilization down-scaling.
- **E4 (Cost-Sensitive Supervised LightGBM):** Fits three lightweight gradient-boosted regressors $\hat{Q}_k(\mathbf{c}_i)$ strictly on the training split (using C++ `booster_.predict()` in `~0.33 ms`) and selects $\arg\max_k \hat{U}(k; i, c)$ using live contention cost estimates. Evaluated in both **Pre-Route** and **Hybrid Cascade** variants.
- **E5a (`LinUCB` & Discounted `D-LinUCB`):** Disjoint ridge-regression contextual bandits over a 12-dimensional visual + hardware context vector with $O(d^2)$ Sherman-Morrison updates (`0.05 ms` decision latency), evaluated under both full feedback and realistic 10% periodic Tier-3 teacher auditing.

---

## IV. Experimental Methodology

All experiments ran on an **NVIDIA GeForce RTX 3050 Laptop GPU** (4095.5 MB VRAM, 16 SMs, Compute Capability 8.6, 72.7 W enforced cap, CUDA 12.4, PyTorch 2.6.0, Ultralytics 8.4.230, Python 3.11.15). We explicitly distinguish this **controlled laptop contention emulation** from native ultra-low-power embedded hardware (e.g., Jetson Orin Nano). All latency measurements use GPU warm-up, `torch.cuda.synchronize()`, cool-down pauses, and include all routing/monitoring overhead. Offline policy comparisons (Months 3–4) use 5 random seeds with 95% confidence intervals and paired Wilcoxon signed-rank tests on 500 COCO `val2017` [15] images; live end-to-end GPU and zero-shot visual degradation benchmarks (Month 5) evaluate 100 strictly held-out COCO `val2017` images.

---

## V. Experimental Results and Analysis

### A. Hardware-Grounded Tier Selection (Month 1)
Benchmarking six YOLO11 candidates (`n@320`, `n@640`, `s@640`, `m@640`, `l@640`, `x@640`, FP16, 150 iters) revealed that `yolo11n@320` (`27.70 ms`, `0.394 J`) and `yolo11n@640` (`26.45 ms`, `0.395 J`) are launch/CPU-overhead-bound at batch size 1—no faster than `yolo11s@640` (`24.01 ms`, `0.424 J`) despite losing 7.5 official COCO mAP points. Locking `{yolo11s, yolo11m, yolo11x}` yielded a clear latency/energy staircase (`23.98 ms / 0.422 J` → `53.30 ms / 1.069 J` → `101.84 ms / 2.181 J`) fitting in **522.0 MB peak reserved VRAM**.

On 500 COCO `val2017` images (Table I), large-object AP nearly saturated at Tier 2 (`0.740` vs. `0.745`), whereas **small-object AP gained +11.3 points** (`0.291 → 0.404`) from Tier 1 to Tier 3.

**Table I: Static COCO `val2017` Baseline (500 Images, RTX 3050, FP16)**

| Tier | Model | `mAP@50:95` | `mAP@50` | `AP_small` | `AP_large` | Frame F1@50 | Mean / P95 Lat (ms) | GPU Energy (J/frame) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 | `yolo11s` | 0.5003 | 0.6661 | 0.2912 | 0.6978 | 0.7073 | 48.2 / 80.5 | 0.936 |
| Tier 2 | `yolo11m` | 0.5416 | 0.7114 | 0.3657 | 0.7400 | 0.7437 | 53.0 / 86.9 | 1.005 |
| Tier 3 | `yolo11x` | 0.5709 | 0.7363 | 0.4039 | 0.7447 | 0.7644 | 82.8 / 206.4 | 1.716 |

### B. Pre-Inference vs. Post-Tier-1 Complexity Signals (Month 2)
On 54.0% of COCO frames, Tier 1 was already within 0.01 F1@50 of Tier 3; on 29.8% of frames, Tier 3 gained $\ge +0.10$ F1@50. Zero-DNN pre-inference features (`1.58 ms` mean CPU) correlated significantly ($p < 0.001$) but moderately with $Q_1$ (`sobel_std`: $\rho=-0.238$, `sobel_mean`: $\rho=-0.217$), whereas post-Tier-1 confidence features were over 2× stronger (`t1_conf_mean`: $\rho=+0.582$, $\rho(\text{gain}_{T3})=-0.210$; see `results/figures/fig2_complexity_correlations.png`).

### C. Contention-Aware Routing vs. Contention-Blind Cascading (Month 3)
Hardware contention profiling confirmed severe scaling under load: `yolo11x` increased from `75.2 ms / 1.63 J` (`low`) to `206.7 ms / 4.70 J` (`high`). Across 5 random seeds (Table II; `results/figures/fig1_pareto_frontiers.png`), **contention-blind cascading (`Content_Only_Cascade`) collapsed under load**, hitting `291.1 ms` mean (`718.6 ms` P95) and `3.93 J` under `high` contention (`U = -0.8687`), worse than static `yolo11x` (`-0.6098`). Resource-aware policies (`Resource_Only`, `E3`, `E4`) automatically shed Tier-3 load under high contention, cutting energy by **63%** (`4.70 J → 1.75 J`).

**Table II: 5-Seed Balanced Operating Point Comparison Across Contention Regimes**

| Policy | Low: `U` / F1 / Lat / Energy | Medium: `U` / F1 / Lat / Energy | High: `U` / F1 / Lat / Energy |
| :--- | :---: | :---: | :---: |
| `Oracle_UpperBound` | `+0.4214` / `0.788` / `48.4 ms` / `0.54 J` | `+0.3457` / `0.785` / `69.1 ms` / `0.89 J` | `+0.0306` / `0.757` / `141.3 ms` / `1.88 J` |
| `E2b_Fixed_T2 (11m)` | `+0.3779` / `0.746` / `55.0 ms` / `0.58 J` | `+0.2838` / `0.746` / `84.8 ms` / `0.92 J` | `-0.1268` / `0.746` / `169.7 ms` / `2.04 J` |
| `E1_Fixed_T1 (11s)` | `+0.3611` / `0.717` / `50.9 ms` / `0.43 J` | `+0.2831` / `0.717` / `71.9 ms` / `0.77 J` | `-0.0999` / `0.717` / `163.4 ms` / `1.75 J` |
| `E4_Supervised_PreRoute` | `+0.3708` / `0.736` / `54.5 ms` / `0.51 J` | `+0.2817` / `0.734` / `79.3 ms` / `0.84 J` | `-0.1115` / `0.717` / `165.9 ms` / `1.75 J` |
| `E2_Fixed_T3 (11x)` | `+0.2435` / `0.767` / `84.2 ms` / `1.63 J` | `+0.1787` / `0.767` / `99.0 ms` / `1.98 J` | `-0.6098` / `0.767` / `231.5 ms` / `4.70 J` |
| `Content_Only_Cascade` | `+0.2250` / `0.752` / `95.1 ms` / `1.15 J` | `+0.0465` / `0.752` / `130.6 ms` / `1.71 J` | `-0.8687` / `0.752` / `291.1 ms` / `3.93 J` |

### D. Online Contextual Bandits & RL Parsimony Audit (Month 4)
On the 1,200-frame non-stationary stream (`low` → unseen `severe_spike` → `medium` → `high`; `results/figures/fig3_nonstationary_phases.png`), `E5a_LinUCB_Full` (`U = +0.1401`, `0.050 ms` decide) outperformed `E4_Supervised_StaleCost` (`U = +0.1187`, `0.340 ms` decide) and static `yolo11m`/`yolo11x`. However, `E3_Rule_Joint` (`+0.1530`) and `E4_Supervised_LiveCost` (`+0.1479`) outperformed cold-start bandits because live NVML telemetry reacts on frame 1 without exploration regret. Moreover, unconditional 10% Tier-3 teacher auditing (`E5a_DLinUCB_Audit10pct`, `U = +0.0316`) added `+17.4 ms` and `+0.365 J/frame` during the spike. **Parsimony Verdict:** Because even $O(d^2)$ linear bandits incur measurable exploration regret over 300-frame shifts and per-frame selection lacks multi-step MDP state coupling, full Deep RL (`PPO`/`DQN`) is not justified.

### E. Live End-to-End GPU & Zero-Shot Domain Shift Validation (Month 5)
Running all three models live in VRAM on 100 strictly held-out COCO images (Table III; `results/figures/fig4_live_e2e_domain_shift.png`) confirmed peak PyTorch VRAM of `391–637 MB`. Under live `low` contention, `E4_Supervised_PreRoute` achieved `0.5913` `mAP@50:95` (97.9% of `yolo11x`) at `29.7 ms` (2.33× faster) and `0.454 J/frame` (**64.8% energy reduction**). Under live `high` contention, `E4` reduced latency by 2.25× (`110.2 ms` vs. `248.0 ms`) and energy by **58.8%** (`2.215 J` vs. `5.373 J`), while online `E5a_LinUCB` preserved `0.5910` mAP at 41.6% lower energy. Across unseen visual degradations (`low_light`, `motion_blur`, `fog_haze`), `E3` and `E4` consistently saved **47–59% GPU energy** vs. `yolo11x` while outperforming `yolo11s` (notably under `motion_blur`: `0.3877` vs. `0.3372` mAP).

**Table III: Live VRAM-Resident RTX 3050 End-to-End Validation (100 Held-Out COCO Images)**

| Policy | Live Low: `mAP@50:95` / Lat / P95 / Energy | Live High: `mAP@50:95` / Lat / P95 / Energy |
| :--- | :---: | :---: |
| `E1_Fixed_T1 (11s)` | `0.5505` / `53.4 ms` / `197.5 ms` / `0.772 J` | `0.5505` / `70.8 ms` / `118.7 ms` / `1.369 J` |
| `E2b_Fixed_T2 (11m)` | `0.6073` / `47.4 ms` / `112.6 ms` / `0.759 J` | `0.6073` / `161.7 ms` / `270.7 ms` / `3.213 J` |
| `E2_Fixed_T3 (11x)` | `0.6039` / `69.2 ms` / `179.3 ms` / `1.292 J` | `0.6039` / `248.0 ms` / `395.6 ms` / `5.373 J` |
| `E3_Rule_Joint` | `0.6025` / `33.7 ms` / `51.5 ms` / `0.575 J` | `0.5662` / `172.5 ms` / `259.4 ms` / `3.464 J` |
| `E4_Supervised_PreRoute` | **`0.5913` / `29.7 ms` / `37.4 ms` / `0.454 J`** | **`0.5564` / `110.2 ms` / `152.1 ms` / `2.215 J`** |
| `E5a_LinUCB_Online` | `0.5530` / `31.5 ms` / `53.4 ms` / `0.457 J` | `0.5910` / `156.3 ms` / `244.7 ms` / `3.136 J` |

---

## VI. Limitations and Future Work

1. **Laptop Emulation vs. Embedded Edge Silicon:** Our RTX 3050 Laptop GPU (72.7 W cap) emulates edge contention but differs from 7–15 W embedded SoCs (e.g., NVIDIA Jetson Orin Nano). Porting our engine to TensorRT on Jetson is a direct next step.
2. **GPU-Only Power Telemetry:** NVML reports GPU board power only, excluding CPU and DRAM energy. System-wide wall-power instrumentation (e.g., INA3221 on Jetson) would capture total device energy.
3. **Dataset Scale & Cross-Dataset Training:** While we validated zero-shot on synthetic lighting/blur/fog shifts, scaling training from 500 to all 5,000 COCO `val2017` images and evaluating fine-tuned tiers on BDD100K [16] and VisDrone2019 [17] will further narrow the gap to the Oracle upper bound.
4. **Contention-Gated Auditing:** Triggering online Tier-3 teacher audits strictly during idle GPU windows (`gpu_util < 50%`) is a promising extension to eliminate the high-contention audit penalty discovered in Month 4.

---

## VII. Conclusion

Dynamic model selection over a VRAM-resident multi-tier YOLO11 bank substantially improves the accuracy–latency–energy Pareto frontier on edge-class GPUs, **provided** the tier bank is empirically grounded on real hardware latency, routing accounts for live hardware contention, and double-execution cascade penalties are avoided under load. Our comparative evaluation demonstrates that lightweight supervised pre-routing paired with asynchronous NVML telemetry delivers 2.25–2.33× speedups and 58.8–64.8% GPU energy reductions over static heavyweight inference with minimal mAP loss, while avoiding the exploration regret and complexity of Deep RL.

---

## References

1. Y. Han et al., "Dynamic Neural Networks: A Survey," *IEEE TPAMI*, 2022. DOI: `10.1109/TPAMI.2021.3117837`
2. S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks," *IEEE ICPR*, 2016. DOI: `10.1109/ICPR.2016.7900006`
3. G. Huang et al., "Multi-Scale Dense Networks for Resource Efficient Image Classification (MSDNet)," *ICLR*, 2018. DOI: `10.48550/arXiv.1703.09844`
4. D. Kang et al., "NoScope: Optimizing Neural Network Queries over Video at Scale," *PVLDB*, vol. 10, no. 11, 2017. DOI: `10.48550/arXiv.1703.02529`
5. J. Jiang et al., "Chameleon: Scalable Adaptation of Video Analytics," *ACM SIGCOMM*, 2018. DOI: `10.1145/3230543.3230574`
6. X. Ran et al., "DeepDecision: A Mobile Deep Learning Framework for Edge Video Analytics," *IEEE INFOCOM*, 2018. DOI: `10.1109/INFOCOM.2018.8485905`
7. Y. Li et al., "Reducto: On-Camera Filtering for Resource-Efficient Real-Time Video Analytics," *ACM SIGCOMM*, 2020. DOI: `10.1145/3387514.3405874`
8. C. Wan et al., "ALERT: Accurate Learning for Energy and Timeliness," *USENIX ATC*, 2020. https://www.usenix.org/conference/atc20/presentation/wan
9. R. Xu et al., "ApproxDet: Content and Contention-Aware Approximate Object Detection for Mobiles," *ACM SenSys*, 2020. DOI: `10.1145/3384419.3431159`
10. S. Jiang et al., "Flexible High-Resolution Object Detection on Edge Devices with Tunable Latency (Remix)," *ACM MobiCom*, 2021. DOI: `10.1145/3447993.3483274`
11. R. Han et al., "LegoDNN: Block-grained Scaling of Deep Neural Networks for Mobile Vision," *ACM MobiCom*, 2021. DOI: `10.1145/3447993.3483249`
12. M. Li et al., "AppealNet: An Efficient and Highly-Accurate Edge/Cloud Collaborative Architecture for DNN Inference," *ACM/IEEE DAC*, 2021. DOI: `10.1109/DAC18074.2021.9586176`
13. M. Zhang et al., "CASVA: Configuration-Adaptive Streaming for Live Video Analytics," *IEEE INFOCOM*, 2022. DOI: `10.1109/INFOCOM48880.2022.9796875`
14. X. Dai et al., "AxiomVision: Accuracy-Guaranteed Adaptive Visual Model Selection for Perspective-Aware Video Analytics," *ACM MM*, 2024. DOI: `10.1145/3664647.3681269`
15. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," *ECCV*, 2014. https://cocodataset.org/
16. F. Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning," *IEEE/CVF CVPR*, 2020. https://www.bdd100k.com/
17. P. Zhu et al., "Detection and Tracking Meet Drones Challenge (VisDrone)," *IEEE TPAMI*, vol. 44, no. 11, pp. 7380–7399, 2022. DOI: `10.1109/TPAMI.2021.3119563`
