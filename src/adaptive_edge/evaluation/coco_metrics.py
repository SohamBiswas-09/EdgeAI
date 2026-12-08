"""COCO category mapping and per-frame object detection quality metrics.

Standard mAP is a dataset-level metric. For adaptive routing, Oracle construction,
and contextual bandit rewards, we also need a deterministic per-frame quality scalar
Q(t) in [0, 1] computed via greedy class-aware IoU matching against ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# Official mapping from 0-indexed YOLO/COCO-80 class IDs to COCO 2017 91-index category_ids.
COCO80_TO_COCO91: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)


@dataclass(frozen=True)
class FrameQualityResult:
    """Per-frame detection quality and post-inference confidence statistics."""

    num_gt: int
    num_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_50: float
    mean_matched_iou: float
    conf_mean: float
    conf_min: float
    conf_max: float
    conf_std: float
    small_box_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a.astype(np.float64)
    b = boxes_b.astype(np.float64)

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0.0, inter / union, 0.0)


def compute_frame_quality(
    gt_boxes_xyxy: np.ndarray,
    gt_cat_ids: np.ndarray,
    pred_boxes_xyxy: np.ndarray,
    pred_cat_ids: np.ndarray,
    pred_confs: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    small_area_px: float = 32.0 * 32.0,
) -> FrameQualityResult:
    """Compute greedy class-aware per-frame F1@0.5, Precision, Recall, and confidence stats."""
    keep = pred_confs >= conf_threshold
    p_boxes = pred_boxes_xyxy[keep]
    p_cats = pred_cat_ids[keep]
    p_confs = pred_confs[keep]

    num_gt = int(len(gt_boxes_xyxy))
    num_pred = int(len(p_boxes))

    if num_pred > 0:
        order = np.argsort(-p_confs)
        p_boxes = p_boxes[order]
        p_cats = p_cats[order]
        p_confs = p_confs[order]
        conf_mean = float(np.mean(p_confs))
        conf_min = float(np.min(p_confs))
        conf_max = float(np.max(p_confs))
        conf_std = float(np.std(p_confs))
        p_areas = np.maximum(0.0, p_boxes[:, 2] - p_boxes[:, 0]) * np.maximum(
            0.0, p_boxes[:, 3] - p_boxes[:, 1]
        )
        small_box_ratio = float(np.mean(p_areas < small_area_px))
    else:
        conf_mean = conf_min = conf_max = conf_std = 0.0
        small_box_ratio = 0.0

    if num_gt == 0 and num_pred == 0:
        return FrameQualityResult(
            num_gt=0,
            num_pred=0,
            tp=0,
            fp=0,
            fn=0,
            precision=1.0,
            recall=1.0,
            f1_50=1.0,
            mean_matched_iou=1.0,
            conf_mean=0.0,
            conf_min=0.0,
            conf_max=0.0,
            conf_std=0.0,
            small_box_ratio=0.0,
        )

    if num_gt == 0 or num_pred == 0:
        return FrameQualityResult(
            num_gt=num_gt,
            num_pred=num_pred,
            tp=0,
            fp=num_pred,
            fn=num_gt,
            precision=0.0,
            recall=0.0,
            f1_50=0.0,
            mean_matched_iou=0.0,
            conf_mean=conf_mean,
            conf_min=conf_min,
            conf_max=conf_max,
            conf_std=conf_std,
            small_box_ratio=small_box_ratio,
        )

    iou_mat = compute_iou_matrix(p_boxes, gt_boxes_xyxy)
    matched_gt = np.zeros(num_gt, dtype=bool)
    matched_ious: list[float] = []
    tp = 0

    for i in range(num_pred):
        same_class = (gt_cat_ids == p_cats[i]) & (~matched_gt)
        if not np.any(same_class):
            continue
        candidate_indices = np.where(same_class)[0]
        best_local = int(np.argmax(iou_mat[i, candidate_indices]))
        best_gt_idx = int(candidate_indices[best_local])
        best_iou = float(iou_mat[i, best_gt_idx])
        if best_iou >= iou_threshold:
            matched_gt[best_gt_idx] = True
            matched_ious.append(best_iou)
            tp += 1

    fp = num_pred - tp
    fn = num_gt - tp
    precision = tp / num_pred if num_pred > 0 else 0.0
    recall = tp / num_gt if num_gt > 0 else 0.0
    f1_50 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return FrameQualityResult(
        num_gt=num_gt,
        num_pred=num_pred,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1_50=round(f1_50, 6),
        mean_matched_iou=round(mean_iou, 6),
        conf_mean=round(conf_mean, 6),
        conf_min=round(conf_min, 6),
        conf_max=round(conf_max, 6),
        conf_std=round(conf_std, 6),
        small_box_ratio=round(small_box_ratio, 6),
    )
