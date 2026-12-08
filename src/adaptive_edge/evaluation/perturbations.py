"""Deterministic visual domain-shift perturbations for unseen edge camera conditions.

Simulates real-world edge degradations (low-light/night, motion blur, fog/haze)
without altering object bounding-box coordinates, enabling exact zero-shot COCO mAP
and per-frame F1 evaluation under unseen visual domains.
"""

from __future__ import annotations

import cv2
import numpy as np

PERTURBATIONS: tuple[str, ...] = ("clean", "low_light", "motion_blur", "fog_haze")


def apply_perturbation(frame_bgr: np.ndarray, kind: str, seed: int = 42) -> np.ndarray:
    """Apply a deterministic visual degradation to a BGR uint8 image."""
    if kind == "clean":
        return frame_bgr

    img = frame_bgr.astype(np.float32) / 255.0

    if kind == "low_light":
        # Gamma darkening + mild low-light sensor noise
        dark = np.power(np.clip(img, 0.0, 1.0), 2.4) * 0.55
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.025, size=dark.shape).astype(np.float32)
        out = np.clip(dark + noise, 0.0, 1.0)
        return (out * 255.0).astype(np.uint8)

    if kind == "motion_blur":
        ksize = 11
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0 / ksize
        blurred = cv2.filter2D(frame_bgr, -1, kernel)
        return blurred

    if kind == "fog_haze":
        # Contrast attenuation + uniform atmospheric veil
        veil = 0.52
        alpha = 0.50
        hazy = np.clip(alpha * img + (1.0 - alpha) * veil, 0.0, 1.0)
        return (hazy * 255.0).astype(np.uint8)

    raise ValueError(f"Unknown perturbation '{kind}'. Choose from {PERTURBATIONS}.")
