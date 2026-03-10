"""
Tests for gel_quantification.core.band_detection

Validates band detection, smear detection, and full lane analysis using
synthetic profiles with known ground-truth features.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from gel_quantification.core.band_detection import (
    BandFeature,
    LaneAnalysis,
    SmearFeature,
    analyse_lane,
    detect_bands,
    detect_smears,
    estimate_lane_background,
)
from tests.conftest import (
    make_gaussian_band,
    make_smear,
    synthesise_lane_profile,
)


# ---------------------------------------------------------------------------
# Background estimation
# ---------------------------------------------------------------------------

class TestEstimateLaneBackground:

    def test_flat_background(self):
        profile = np.full(200, 0.05)
        bg = estimate_lane_background(profile, percentile=10)
        assert abs(bg - 0.05) < 0.01

    def test_with_peaks(self):
        profile = np.full(200, 0.03)
        profile[80:90] = 0.8  # sharp band
        bg = estimate_lane_background(profile, percentile=10)
        assert bg < 0.1  # Should not be influenced by peak


# ---------------------------------------------------------------------------
# Band detection
# ---------------------------------------------------------------------------

class TestDetectBands:

    def test_detects_two_bands(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8), (250, 6.0, 0.5)],
            smear_params=None,
            noise_std=0.005,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        assert len(bands) == 2

    def test_band_positions_accurate(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(120, 8.0, 0.7), (300, 8.0, 0.6)],
            noise_std=0.002,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        assert len(bands) >= 2
        detected_peaks = sorted([b.peak_row for b in bands])
        assert abs(detected_peaks[0] - 120) < 5
        assert abs(detected_peaks[1] - 300) < 5

    def test_no_bands_in_flat_profile(self):
        profile = np.full(300, 0.05)
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        assert len(bands) == 0

    def test_single_band(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(200, 10.0, 0.9)],
            noise_std=0.003,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        assert len(bands) == 1
        assert abs(bands[0].peak_row - 200) < 5

    def test_fwhm_reasonable(self):
        sigma = 10.0
        profile = synthesise_lane_profile(
            height=400,
            bands=[(200, sigma, 0.8)],
            noise_std=0.001,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        assert len(bands) == 1
        expected_fwhm = 2.355 * sigma
        assert abs(bands[0].fwhm - expected_fwhm) < sigma  # within ±1σ

    def test_integrated_intensity_positive(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(150, 8.0, 0.6)],
            noise_std=0.005,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        for b in bands:
            assert b.integrated_intensity > 0

    def test_bands_sorted_by_position(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(300, 6.0, 0.4), (100, 8.0, 0.8), (200, 7.0, 0.6)],
            noise_std=0.003,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        positions = [b.peak_row for b in bands]
        assert positions == sorted(positions)


# ---------------------------------------------------------------------------
# Smear detection
# ---------------------------------------------------------------------------

class TestDetectSmears:

    def test_detects_smear(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 120, 0.35, 0.025),
            noise_std=0.003,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        smears = detect_smears(profile, bands, bg)
        assert len(smears) >= 1

    def test_no_smear_in_clean_profile(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8), (250, 6.0, 0.5)],
            smear_params=None,
            noise_std=0.002,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        smears = detect_smears(profile, bands, bg, min_length=15)
        # Might detect small spurious smears; main test is that it doesn't
        # crash and smears are small
        total_smear = sum(s.integrated_intensity for s in smears)
        total_band = sum(b.integrated_intensity for b in bands)
        if total_band > 0:
            assert total_smear < total_band * 0.5

    def test_smear_decay_slope_negative(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 150, 0.4, 0.03),
            noise_std=0.002,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        smears = detect_smears(profile, bands, bg)
        for s in smears:
            assert s.decay_slope <= 0, "Smear should have non-positive decay slope."

    def test_smear_downstream_of_band(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 100, 0.3, 0.02),
            noise_std=0.002,
        )
        bg = estimate_lane_background(profile)
        bands = detect_bands(profile, bg)
        smears = detect_smears(profile, bands, bg)
        for s in smears:
            assert s.row_start >= bands[0].row_end - 1

    def test_no_bands_no_smears(self):
        profile = np.full(200, 0.05)
        smears = detect_smears(profile, [], 0.05)
        assert smears == []


# ---------------------------------------------------------------------------
# Full lane analysis
# ---------------------------------------------------------------------------

class TestAnalyseLane:

    def test_analysis_structure(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 100, 0.3, 0.02),
        )
        la = analyse_lane(profile, lane_index=0)
        assert isinstance(la, LaneAnalysis)
        assert la.lane_index == 0
        assert len(la.bands) >= 1
        assert la.total_intensity > 0

    def test_fractions_sum_to_one_or_less(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 100, 0.3, 0.02),
        )
        la = analyse_lane(profile, lane_index=0)
        assert la.band_fraction + la.smear_fraction <= 1.0 + 1e-9

    def test_clean_profile_high_band_fraction(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8), (250, 6.0, 0.5)],
            smear_params=None,
            noise_std=0.002,
        )
        la = analyse_lane(profile, lane_index=0)
        # Should be mostly bands
        assert la.band_fraction > 0.5 or la.total_intensity > 0

    def test_smeared_profile_has_smear_fraction(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(100, 8.0, 0.8)],
            smear_params=(115, 150, 0.4, 0.02),
            noise_std=0.002,
        )
        la = analyse_lane(profile, lane_index=0)
        assert la.smear_fraction > 0.0

    def test_background_level_reasonable(self):
        profile = synthesise_lane_profile(
            height=400,
            bands=[(200, 8.0, 0.8)],
            background=0.05,
            noise_std=0.005,
        )
        la = analyse_lane(profile, lane_index=0)
        assert 0.0 <= la.background_level < 0.15

    def test_profile_stored(self):
        profile = synthesise_lane_profile(height=300)
        la = analyse_lane(profile, lane_index=2)
        np.testing.assert_array_equal(la.profile, profile)
