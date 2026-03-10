"""
Tests for gel_quantification.core.image_io

Validates image loading, preprocessing pipeline stages, and the
GelImage container.  Uses synthetic arrays and temporary files.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gel_quantification.core.image_io import (
    GelImage,
    correct_background,
    denoise,
    ensure_bright_bands,
    estimate_background,
    load_and_preprocess,
    load_image,
    preprocess,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_temp_image(arr: np.ndarray, suffix: str = ".png") -> Path:
    """Save a float64 [0,1] array as an 8-bit grayscale image in a temp file."""
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    img.save(tmp.name)
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# load_image
# ---------------------------------------------------------------------------

class TestLoadImage:

    def test_loads_png(self):
        arr = np.random.RandomState(0).rand(100, 80)
        path = _save_temp_image(arr, ".png")
        loaded = load_image(path)
        assert loaded.shape == (100, 80)
        assert loaded.dtype == np.float64
        assert 0.0 <= loaded.min() and loaded.max() <= 1.0

    def test_loads_jpeg(self):
        arr = np.random.RandomState(1).rand(50, 60)
        path = _save_temp_image(arr, ".jpg")
        loaded = load_image(path)
        assert loaded.shape == (50, 60)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/img.png")

    def test_unsupported_extension(self, tmp_path):
        bad = tmp_path / "file.xyz"
        bad.write_text("not an image")
        with pytest.raises(ValueError, match="Unsupported extension"):
            load_image(bad)


# ---------------------------------------------------------------------------
# Background estimation and correction
# ---------------------------------------------------------------------------

class TestBackgroundCorrection:

    def test_uniform_image_background(self):
        img = np.full((100, 100), 0.5)
        bg = estimate_background(img)
        np.testing.assert_allclose(bg, 0.5, atol=0.01)

    def test_correction_normalises(self):
        img = np.random.RandomState(2).rand(100, 100) * 0.3 + 0.4
        corrected = correct_background(img, block_size=32)
        assert corrected.min() >= 0.0
        assert corrected.max() <= 1.0 + 1e-9

    def test_correction_reduces_slow_variation(self):
        # Create image with a gradient background plus a localised signal
        gradient = np.linspace(0.2, 0.8, 100)[np.newaxis, :].repeat(100, axis=0)
        signal = gradient.copy()
        signal[40:60, 45:55] += 0.3  # localised bright patch
        corrected = correct_background(signal, block_size=64)
        # The corrected signal variance in the background-only rows should
        # be lower than the original gradient variance in those same rows
        bg_rows = np.concatenate([corrected[:30, :].ravel(),
                                  corrected[70:, :].ravel()])
        orig_bg = np.concatenate([signal[:30, :].ravel(),
                                  signal[70:, :].ravel()])
        assert bg_rows.std() < orig_bg.std()


# ---------------------------------------------------------------------------
# Denoise
# ---------------------------------------------------------------------------

class TestDenoise:

    def test_even_kernel_raises(self):
        with pytest.raises(ValueError, match="odd"):
            denoise(np.zeros((10, 10)), kernel_size=4)

    def test_reduces_noise(self):
        rng = np.random.RandomState(3)
        clean = np.full((100, 100), 0.5)
        noisy = clean + rng.normal(0, 0.1, clean.shape)
        denoised = denoise(noisy, kernel_size=3)
        assert np.std(denoised - clean) < np.std(noisy - clean)

    def test_preserves_shape(self):
        img = np.random.RandomState(4).rand(80, 120)
        assert denoise(img, kernel_size=5).shape == (80, 120)


# ---------------------------------------------------------------------------
# Intensity inversion
# ---------------------------------------------------------------------------

class TestEnsureBrightBands:

    def test_inverts_bright_background(self):
        """Image with mean > 0.5 should be inverted."""
        bright_bg = np.full((50, 50), 0.8)
        result = ensure_bright_bands(bright_bg)
        assert result.mean() < 0.5

    def test_preserves_dark_background(self):
        """Image with mean < 0.5 should not change."""
        dark_bg = np.full((50, 50), 0.2)
        result = ensure_bright_bands(dark_bg)
        np.testing.assert_allclose(result, dark_bg)


# ---------------------------------------------------------------------------
# Full preprocess pipeline
# ---------------------------------------------------------------------------

class TestPreprocess:

    def test_output_range(self):
        img = np.random.RandomState(5).rand(100, 100)
        out = preprocess(img)
        assert out.min() >= 0.0
        assert out.max() <= 1.0 + 1e-9

    def test_deterministic(self):
        img = np.random.RandomState(6).rand(80, 80)
        a = preprocess(img)
        b = preprocess(img)
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# GelImage container
# ---------------------------------------------------------------------------

class TestGelImage:

    def test_dimensions(self):
        raw = np.zeros((200, 300))
        proc = np.zeros((200, 300))
        gi = GelImage(raw=raw, processed=proc)
        assert gi.height == 200
        assert gi.width == 300

    def test_immutable(self):
        gi = GelImage(raw=np.zeros((10, 10)), processed=np.zeros((10, 10)))
        with pytest.raises(AttributeError):
            gi.raw = np.ones((10, 10))


# ---------------------------------------------------------------------------
# load_and_preprocess
# ---------------------------------------------------------------------------

class TestLoadAndPreprocess:

    def test_round_trip(self):
        arr = np.random.RandomState(7).rand(120, 160) * 0.6 + 0.2
        path = _save_temp_image(arr, ".png")
        gel = load_and_preprocess(path)
        assert isinstance(gel, GelImage)
        assert gel.processed.shape == gel.raw.shape
        assert gel.filepath == path
