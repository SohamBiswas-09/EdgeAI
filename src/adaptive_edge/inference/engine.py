"""Live VRAM-resident multi-tier YOLO inference engine.

Keeps all K detector tiers simultaneously resident in GPU VRAM (verified 522 MB peak
reserved for yolo11s + yolo11m + yolo11x on 4 GB RTX 3050), avoiding per-frame weight
reloading. Strictly accounts for pre-analysis, decision, and synchronized inference time.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("results/.ultralytics").resolve()))

import numpy as np
import torch
from ultralytics import YOLO

from adaptive_edge.analyzers import ComplexityFeatures, PreInferenceAnalyzer
from adaptive_edge.evaluation.coco_metrics import COCO80_TO_COCO91
from adaptive_edge.monitors import AsyncResourceMonitor, ResourceSnapshot


@dataclass(frozen=True)
class InferenceResult:
    """Complete per-frame output and timing breakdown from the live adaptive engine."""

    tier_used: int
    model_name: str
    xyxy: np.ndarray
    confs: np.ndarray
    cat91: np.ndarray
    extract_ms: float
    decide_ms: float
    infer_ms: float
    total_ms: float
    features: ComplexityFeatures | None
    snapshot: ResourceSnapshot


class MultiTierInferenceEngine:
    """VRAM-resident multi-tier YOLO executor coupled with analyzer and async monitor."""

    def __init__(
        self,
        tier_weights: tuple[str, str, str] = ("yolo11s.pt", "yolo11m.pt", "yolo11x.pt"),
        tier_names: tuple[str, str, str] = ("yolo11s", "yolo11m", "yolo11x"),
        device: str = "cuda:0",
        imgsz: int = 640,
        half: bool = True,
        poll_hz: float = 20.0,
    ) -> None:
        self.tier_weights = tier_weights
        self.tier_names = tier_names
        self.device = device
        self.imgsz = imgsz
        self.half = half and device.startswith("cuda") and torch.cuda.is_available()
        self.quantize = "fp16" if self.half else None

        self.analyzer = PreInferenceAnalyzer()
        self.monitor = AsyncResourceMonitor(gpu_index=0, poll_hz=poll_hz)
        self.models: list[YOLO] = []
        self._loaded = False

    def _sync(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def load_and_warmup(self, warmup_iters: int = 10) -> None:
        if self._loaded:
            return
        self.models = []
        for w in self.tier_weights:
            m = YOLO(w)
            m.to(self.device)
            if self.half:
                m.model.half()
            self.models.append(m)

        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for m in self.models:
            for _ in range(warmup_iters):
                _ = m.predict(
                    dummy,
                    imgsz=self.imgsz,
                    device=self.device,
                    quantize=self.quantize,
                    conf=0.001,
                    verbose=False,
                )
        self._sync()
        # Warm up OpenCV analyzer
        for _ in range(5):
            _ = self.analyzer.analyze(dummy)
        self._loaded = True

    def start(self, warmup_iters: int = 10) -> None:
        self.load_and_warmup(warmup_iters=warmup_iters)
        self.monitor.start()

    def stop(self) -> None:
        self.monitor.stop()

    def __enter__(self) -> MultiTierInferenceEngine:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def infer_frame(
        self,
        frame_bgr: np.ndarray,
        selector: Callable[[ComplexityFeatures | None, ResourceSnapshot], int],
        run_pre_analyzer: bool = True,
        is_video_stream: bool = False,
        conf: float = 0.001,
    ) -> InferenceResult:
        """Execute one frame end-to-end through pre-analysis, policy selection, and YOLO."""
        if not self._loaded:
            raise RuntimeError("Engine not loaded. Call start() or load_and_warmup() first.")

        t_e2e_start = time.perf_counter()

        feat: ComplexityFeatures | None = None
        extract_ms = 0.0
        if run_pre_analyzer:
            feat = self.analyzer.analyze(frame_bgr, is_video_stream=is_video_stream)
            extract_ms = feat.extract_ms

        snap = self.monitor.get_latest()

        t_dec0 = time.perf_counter()
        tier = int(selector(feat, snap))
        decide_ms = (time.perf_counter() - t_dec0) * 1000.0
        if tier not in (0, 1, 2):
            raise ValueError(f"Selector returned invalid tier: {tier}")

        self._sync()
        t_inf0 = time.perf_counter()
        res = self.models[tier].predict(
            frame_bgr,
            imgsz=self.imgsz,
            device=self.device,
            quantize=self.quantize,
            conf=conf,
            iou=0.7,
            max_det=300,
            verbose=False,
        )[0]
        self._sync()
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        total_ms = (time.perf_counter() - t_e2e_start) * 1000.0

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float64)
            confs = boxes.conf.detach().cpu().numpy().astype(np.float64)
            cls80 = boxes.cls.detach().cpu().numpy().astype(np.int64)
            cat91 = np.asarray([COCO80_TO_COCO91[c] for c in cls80], dtype=np.int64)
        else:
            xyxy = np.zeros((0, 4), dtype=np.float64)
            confs = np.zeros((0,), dtype=np.float64)
            cat91 = np.zeros((0,), dtype=np.int64)

        return InferenceResult(
            tier_used=tier,
            model_name=self.tier_names[tier],
            xyxy=xyxy,
            confs=confs,
            cat91=cat91,
            extract_ms=round(extract_ms, 4),
            decide_ms=round(decide_ms, 4),
            infer_ms=round(infer_ms, 4),
            total_ms=round(total_ms, 4),
            features=feat,
            snapshot=snap,
        )
