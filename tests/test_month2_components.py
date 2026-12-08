"""Unit tests for PreInferenceAnalyzer and ContentionHarness."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from adaptive_edge.analyzers import PreInferenceAnalyzer
from adaptive_edge.contention import CONTENTION_PROFILES, ContentionHarness


def test_analyzer_distinguishes_blank_vs_complex_scene() -> None:
    analyzer = PreInferenceAnalyzer()
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)

    # Create a cluttered multi-box scene
    cluttered = np.full((480, 640, 3), 240, dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(40):
        x1, y1 = int(rng.integers(0, 580)), int(rng.integers(0, 420))
        x2, y2 = x1 + int(rng.integers(15, 60)), y1 + int(rng.integers(15, 60))
        color = tuple(int(c) for c in rng.integers(0, 200, size=3))
        cv2.rectangle(cluttered, (x1, y1), (x2, y2), color, 2)

    f_blank = analyzer.analyze(blank)
    f_cluttered = analyzer.analyze(cluttered)

    assert f_cluttered.edge_density > f_blank.edge_density
    assert f_cluttered.sobel_mean > f_blank.sobel_mean
    assert f_cluttered.shannon_entropy > f_blank.shannon_entropy
    assert f_cluttered.laplacian_var > f_blank.laplacian_var
    assert len(f_cluttered.to_feature_vector()) == len(f_cluttered.feature_names())


def test_analyzer_video_motion_feature() -> None:
    analyzer = PreInferenceAnalyzer()
    frame1 = np.zeros((240, 320, 3), dtype=np.uint8)
    frame2 = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame2, (50, 50), (150, 150), (255, 255, 255), -1)

    f1 = analyzer.analyze(frame1, is_video_stream=True)
    f2 = analyzer.analyze(frame2, is_video_stream=True)
    assert f1.frame_diff_mean == 0.0
    assert f2.frame_diff_mean > 0.0

    analyzer.reset_temporal_state()
    f3 = analyzer.analyze(frame2, is_video_stream=True)
    assert f3.frame_diff_mean == 0.0


def test_analyzer_speed_budget_under_5ms_cold() -> None:
    analyzer = PreInferenceAnalyzer()
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    # Warm up OpenCV
    _ = analyzer.analyze(img)
    times = [analyzer.analyze(img).extract_ms for _ in range(50)]
    p95 = float(np.percentile(times, 95))
    assert p95 < 5.0


def test_contention_harness_profiles_and_lifecycle() -> None:
    assert set(CONTENTION_PROFILES.keys()) == {"low", "medium", "high", "dynamic_burst"}
    with ContentionHarness("low"):
        time.sleep(0.05)

    with pytest.raises(ValueError):
        ContentionHarness("nonexistent_profile")
