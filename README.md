# Resource-Aware Adaptive Inference for Edge Intelligence

M.Tech CSE Research Project: **Contention- and Content-Aware Dynamic Model Selection for Multi-Tier Edge Object Detection**.

## Project Structure

```text
Edge-AI/
├── configs/                # YAML configs for model tiers, contention profiles, experiments
├── data/                   # Local datasets (gitignored): COCO val2017, BDD100K, VisDrone
├── src/adaptive_edge/      # Core research package
│   ├── monitors/           # Async NVML + psutil resource monitor and energy integrator
│   ├── analyzers/          # (Month 2) Sub-2ms CPU pre-inference complexity features
│   ├── inference/          # (Month 1-2) VRAM-resident multi-tier detector + cascade gate
│   ├── policies/           # (Month 3-4) Static, Rule-Based, Supervised, Contextual Bandit
│   ├── contention/         # (Month 2) Reproducible GPU/CPU contention harness
│   └── evaluation/         # Latency percentiles, Pareto metrics, statistical tests
├── scripts/                # Reproducible CLI experiment entrypoints
├── tests/                  # Unit tests (determinism, telemetry, overhead budgets)
└── results/                # Logged manifests, CSV/JSON metrics, figures
```

## Quickstart (Month 1 — Environment & Static Baselines)

```powershell
# 1. Create virtual environment and install dependencies via uv
uv sync --extra dev

# 2. Verify GPU, CUDA, and NVML power telemetry
uv run python scripts/check_hardware.py

# 3. Run unit tests
uv run pytest

# 4. Benchmark static tiers (YOLO11n / YOLO11s / YOLO11m) + 3-tier VRAM residency check
uv run python scripts/benchmark_tiers.py --config configs/tiers.yaml
```
