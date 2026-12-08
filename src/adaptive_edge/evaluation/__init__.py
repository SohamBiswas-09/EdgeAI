"""Evaluation utilities for COCO mAP and per-frame detection quality."""

from .coco_metrics import (
    COCO80_TO_COCO91,
    FrameQualityResult,
    compute_frame_quality,
    compute_iou_matrix,
)

__all__ = [
    "COCO80_TO_COCO91",
    "FrameQualityResult",
    "compute_frame_quality",
    "compute_iou_matrix",
]
