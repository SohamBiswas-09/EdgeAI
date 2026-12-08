"""Unit tests for COCO category mapping and per-frame quality metrics."""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_edge.evaluation.coco_metrics import (
    COCO80_TO_COCO91,
    compute_frame_quality,
    compute_iou_matrix,
)


def test_coco80_to_coco91_length_and_bounds() -> None:
    assert len(COCO80_TO_COCO91) == 80
    assert COCO80_TO_COCO91[0] == 1
    assert COCO80_TO_COCO91[-1] == 90
    assert len(set(COCO80_TO_COCO91)) == 80


def test_compute_iou_matrix_exact() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50.0 / 150.0)
    assert iou[0, 2] == pytest.approx(0.0)


def test_frame_quality_perfect_match() -> None:
    gt_boxes = np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 160.0, 160.0]])
    gt_cats = np.array([1, 3])
    pred_boxes = gt_boxes.copy()
    pred_cats = gt_cats.copy()
    pred_confs = np.array([0.9, 0.8])

    q = compute_frame_quality(gt_boxes, gt_cats, pred_boxes, pred_cats, pred_confs)
    assert q.tp == 2
    assert q.fp == 0
    assert q.fn == 0
    assert q.f1_50 == pytest.approx(1.0)
    assert q.mean_matched_iou == pytest.approx(1.0)


def test_frame_quality_class_mismatch_and_conf_filtering() -> None:
    gt_boxes = np.array([[10.0, 10.0, 50.0, 50.0]])
    gt_cats = np.array([1])
    # Same box but wrong class (cat 3) + low-confidence correct class (0.10 < 0.25)
    pred_boxes = np.array([[10.0, 10.0, 50.0, 50.0], [10.0, 10.0, 50.0, 50.0]])
    pred_cats = np.array([3, 1])
    pred_confs = np.array([0.85, 0.10])

    q = compute_frame_quality(gt_boxes, gt_cats, pred_boxes, pred_cats, pred_confs)
    assert q.num_pred == 1
    assert q.tp == 0
    assert q.fp == 1
    assert q.fn == 1
    assert q.f1_50 == pytest.approx(0.0)


def test_frame_quality_empty_frame_both_empty() -> None:
    empty_boxes = np.zeros((0, 4))
    empty_ids = np.zeros((0,), dtype=int)
    q = compute_frame_quality(empty_boxes, empty_ids, empty_boxes, empty_ids, np.zeros((0,)))
    assert q.f1_50 == pytest.approx(1.0)
