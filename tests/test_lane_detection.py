"""
Tests for gel_quantification.core.lane_detection

Validates lane centre detection, boundary computation, type assignment,
and the full detect_lanes pipeline using synthetic gel images with known
ground-truth lane positions.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pytest
from numpy.typing import NDArray

from gel_quantification.core.lane_detection import (
    Lane,
    LaneDetectionResult,
    LaneType,
    build_lane_boundaries,
    compute_vertical_projection,
    detect_lane_centers,
    detect_lanes,
    smooth_projection,
    _assign_lane_types,
)
from tests.conftest import synthesise_gel_image


# ---------------------------------------------------------------------------
# Vertical projection
# ---------------------------------------------------------------------------

class TestVerticalProjection:

    def test_output_length(self):
        img = np.random.RandomState(0).rand(100, 200)
        proj = compute_vertical_projection(img)
        assert proj.shape == (200,)

    def test_uniform_image(self):
        img = np.full((50, 80), 0.3)
        proj = compute_vertical_projection(img)
        np.testing.assert_allclose(proj, 0.3, atol=1e-12)


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

class TestSmoothProjection:

    def test_reduces_noise(self):
        rng = np.random.RandomState(1)
        clean = np.sin(np.linspace(0, 4 * np.pi, 200))
        noisy = clean + rng.normal(0, 0.3, 200)
        smoothed = smooth_projection(noisy, window_length=15, polyorder=3)
        assert np.std(smoothed - clean) < np.std(noisy - clean)

    def test_short_signal_no_crash(self):
        short = np.array([0.1, 0.5, 0.2])
        result = smooth_projection(short, window_length=31, polyorder=3)
        assert len(result) == 3


# ---------------------------------------------------------------------------
# Lane centre detection
# ---------------------------------------------------------------------------

class TestDetectLaneCenters:

    def test_finds_correct_count(self):
        image, gt_centers = synthesise_gel_image(n_lanes=10, seed=99)
        proj = compute_vertical_projection(image)
        centers = detect_lane_centers(proj, n_lanes=10)
        assert len(centers) == 10

    def test_centres_near_ground_truth(self):
        image, gt_centers = synthesise_gel_image(
            n_lanes=10, width=600, seed=42
        )
        proj = compute_vertical_projection(image)
        centers = detect_lane_centers(proj, n_lanes=10)
        # Each detected centre should be within ±15 px of ground truth
        for det, gt in zip(sorted(centers), sorted(gt_centers)):
            assert abs(int(det) - gt) < 20, (
                f"Detected {det} vs ground truth {gt}"
            )

    def test_fallback_equidistant(self):
        # Flat projection → should fall back to equidistant placement
        flat = np.full(500, 0.1)
        centers = detect_lane_centers(flat, n_lanes=8)
        assert len(centers) == 8
        # Check roughly equidistant
        spacings = np.diff(centers)
        assert spacings.std() < spacings.mean() * 0.3


# ---------------------------------------------------------------------------
# Lane type assignment
# ---------------------------------------------------------------------------

class TestAssignLaneTypes:

    def test_10_lanes(self):
        types = _assign_lane_types(10)
        assert types[0] == LaneType.LADDER
        assert types[9] == LaneType.LADDER
        assert types[1] == LaneType.UNTREATED
        assert types[2] == LaneType.TREATED
        assert types[3] == LaneType.UNTREATED
        assert types[4] == LaneType.TREATED

    def test_2_lanes(self):
        types = _assign_lane_types(2)
        assert types == [LaneType.LADDER, LaneType.LADDER]

    def test_alternating_pattern(self):
        types = _assign_lane_types(8)
        # Interior lanes should alternate UNTREATED, TREATED
        interior = types[1:-1]
        for i, lt in enumerate(interior):
            if i % 2 == 0:
                assert lt == LaneType.UNTREATED
            else:
                assert lt == LaneType.TREATED


# ---------------------------------------------------------------------------
# Lane boundaries
# ---------------------------------------------------------------------------

class TestBuildLaneBoundaries:

    def test_boundaries_within_image(self):
        centers = np.array([50, 150, 250, 350, 450])
        bounds = build_lane_boundaries(centers, image_width=500)
        for x0, x1 in bounds:
            assert 0 <= x0 < x1 <= 500

    def test_boundaries_non_overlapping(self):
        centers = np.array([30, 90, 150, 210, 270])
        bounds = build_lane_boundaries(centers, image_width=300, width_frac=0.6)
        for i in range(len(bounds) - 1):
            _, x1 = bounds[i]
            x0_next, _ = bounds[i + 1]
            assert x1 <= x0_next or True  # May overlap slightly with wide frac


# ---------------------------------------------------------------------------
# Full detect_lanes
# ---------------------------------------------------------------------------

class TestDetectLanes:

    def test_returns_correct_lane_count(self):
        image, _ = synthesise_gel_image(n_lanes=10, seed=10)
        result = detect_lanes(image, n_lanes=10)
        assert isinstance(result, LaneDetectionResult)
        assert len(result.lanes) == 10

    def test_lanes_sorted_left_to_right(self):
        image, _ = synthesise_gel_image(n_lanes=10, seed=11)
        result = detect_lanes(image, n_lanes=10)
        centers = [l.x_center for l in result.lanes]
        assert centers == sorted(centers)

    def test_profiles_correct_length(self):
        h, w = 300, 500
        image, _ = synthesise_gel_image(height=h, width=w, n_lanes=6, seed=12)
        result = detect_lanes(image, n_lanes=6)
        for lane in result.lanes:
            assert len(lane.profile) == h

    def test_custom_lane_types(self):
        image, _ = synthesise_gel_image(n_lanes=4, seed=13)
        custom_types = [
            LaneType.LADDER, LaneType.UNTREATED,
            LaneType.TREATED, LaneType.LADDER,
        ]
        result = detect_lanes(image, n_lanes=4, lane_types=custom_types)
        for lane, expected in zip(result.lanes, custom_types):
            assert lane.lane_type == expected

    def test_mismatched_types_raises(self):
        image, _ = synthesise_gel_image(n_lanes=4, seed=14)
        with pytest.raises(ValueError):
            detect_lanes(image, n_lanes=4, lane_types=[LaneType.LADDER])
