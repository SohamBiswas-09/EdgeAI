"""Zero-DNN pre-inference input complexity analyzer.

Extracts cheap visual complexity statistics on a downscaled grayscale copy of the
incoming BGR frame strictly BEFORE any detector executes (zero feature leakage).
Target overhead: < 2.0 ms P95 on CPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ComplexityFeatures:
    """Zero-DNN pre-inference visual complexity feature vector."""

    edge_density: float
    sobel_mean: float
    sobel_std: float
    laplacian_var: float
    shannon_entropy: float
    brightness_mean: float
    contrast_std: float
    grid_edge_std: float
    grid_active_ratio: float
    aspect_ratio: float
    log_pixel_area: float
    frame_diff_mean: float
    extract_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_feature_vector(self) -> np.ndarray:
        """Return ordered numeric vector excluding extract_ms (timing metadata)."""
        return np.array(
            [
                self.edge_density,
                self.sobel_mean,
                self.sobel_std,
                self.laplacian_var,
                self.shannon_entropy,
                self.brightness_mean,
                self.contrast_std,
                self.grid_edge_std,
                self.grid_active_ratio,
                self.aspect_ratio,
                self.log_pixel_area,
                self.frame_diff_mean,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "edge_density",
            "sobel_mean",
            "sobel_std",
            "laplacian_var",
            "shannon_entropy",
            "brightness_mean",
            "contrast_std",
            "grid_edge_std",
            "grid_active_ratio",
            "aspect_ratio",
            "log_pixel_area",
            "frame_diff_mean",
        ]


class PreInferenceAnalyzer:
    """Fast CPU visual complexity extractor operating on downscaled grayscale frames."""

    def __init__(
        self,
        analysis_width: int = 128,
        analysis_height: int = 96,
        canny_low: int = 80,
        canny_high: int = 160,
        grid_size: int = 4,
    ) -> None:
        self.analysis_width = analysis_width
        self.analysis_height = analysis_height
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.grid_size = grid_size
        self._prev_gray: np.ndarray | None = None

    def reset_temporal_state(self) -> None:
        """Reset previous-frame buffer (call between independent images or video clips)."""
        self._prev_gray = None

    def analyze(self, frame_bgr: np.ndarray, is_video_stream: bool = False) -> ComplexityFeatures:
        """Extract zero-DNN complexity features from a BGR image/frame."""
        t0 = time.perf_counter()

        if frame_bgr is None or frame_bgr.ndim < 2:
            raise ValueError("Input frame must be a valid 2D or 3D image array.")

        orig_h, orig_w = frame_bgr.shape[:2]
        aspect_ratio = float(orig_w) / max(1.0, float(orig_h))
        log_pixel_area = math.log1p(float(orig_w * orig_h))

        small = cv2.resize(
            frame_bgr,
            (self.analysis_width, self.analysis_height),
            interpolation=cv2.INTER_LINEAR,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

        # 1. Brightness & contrast
        brightness_mean = float(np.mean(gray)) / 255.0
        contrast_std = float(np.std(gray)) / 255.0

        # 2. Canny edge density & 4x4 spatial edge distribution
        edges = cv2.Canny(gray, self.canny_low, self.canny_high)
        edge_bin = (edges > 0).astype(np.float32)
        edge_density = float(np.mean(edge_bin))

        g = self.grid_size
        cell_h = self.analysis_height // g
        cell_w = self.analysis_width // g
        cropped = edge_bin[: cell_h * g, : cell_w * g]
        grid_means = cropped.reshape(g, cell_h, g, cell_w).mean(axis=(1, 3))
        grid_edge_std = float(np.std(grid_means))
        grid_active_ratio = float(np.mean(grid_means > 0.05))

        # 3. Gradient magnitude (Sobel)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        sobel_mean = float(np.mean(grad_mag)) / 255.0
        sobel_std = float(np.std(grad_mag)) / 255.0

        # 4. Laplacian variance (focus / high-frequency detail, log-scaled for stability)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        laplacian_var = math.log1p(float(np.var(lap)))

        # 5. Shannon entropy over 64-bin grayscale histogram
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
        probs = hist / max(1.0, float(np.sum(hist)))
        nz = probs[probs > 0]
        shannon_entropy = float(-np.sum(nz * np.log2(nz)))

        # 6. Temporal frame-difference motion (video streams only)
        if is_video_stream and self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            frame_diff_mean = float(np.mean(diff)) / 255.0
        else:
            frame_diff_mean = 0.0

        if is_video_stream:
            self._prev_gray = gray

        extract_ms = (time.perf_counter() - t0) * 1000.0

        return ComplexityFeatures(
            edge_density=round(edge_density, 6),
            sobel_mean=round(sobel_mean, 6),
            sobel_std=round(sobel_std, 6),
            laplacian_var=round(laplacian_var, 6),
            shannon_entropy=round(shannon_entropy, 6),
            brightness_mean=round(brightness_mean, 6),
            contrast_std=round(contrast_std, 6),
            grid_edge_std=round(grid_edge_std, 6),
            grid_active_ratio=round(grid_active_ratio, 6),
            aspect_ratio=round(aspect_ratio, 6),
            log_pixel_area=round(log_pixel_area, 6),
            frame_diff_mean=round(frame_diff_mean, 6),
            extract_ms=round(extract_ms, 4),
        )
