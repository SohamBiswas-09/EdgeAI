"""Unit tests for visual perturbations and live engine interface."""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_edge.evaluation.perturbations import PERTURBATIONS, apply_perturbation


def test_perturbations_preserve_shape_dtype_and_modify_pixels() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(30, 220, size=(120, 160, 3), dtype=np.uint8)

    for kind in PERTURBATIONS:
        out = apply_perturbation(img, kind, seed=42)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        if kind == "clean":
            assert np.array_equal(out, img)
        else:
            assert not np.array_equal(out, img)

    # Low-light should strictly lower mean brightness
    dark = apply_perturbation(img, "low_light", seed=42)
    assert float(dark.mean()) < float(img.mean()) * 0.5


def test_unknown_perturbation_raises() -> None:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply_perturbation(img, "invalid_shift")
