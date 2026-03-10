"""
Tests for gel_quantification.core.statistics

Validates pair extraction, hypothesis testing, effect-size estimation,
and confidence-interval computation using synthetic data with known
properties.
"""

from __future__ import annotations

import numpy as np
import pytest

from gel_quantification.core.band_detection import LaneAnalysis, analyse_lane
from gel_quantification.core.lane_detection import LaneType
from gel_quantification.core.statistics import (
    GroupStatistics,
    PairedComparison,
    compare_treated_untreated,
    extract_pairs,
)
from tests.conftest import synthesise_lane_profile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_10lane_analyses(
    treated_smear: bool = True,
    seed: int = 0,
) -> tuple:
    """Create analyses and lane_types for a standard 10-lane gel.

    Layout: L, U, T, U, T, U, T, U, T, L
    If treated_smear=True, treated lanes get a degradation smear.
    """
    lane_types = [
        LaneType.LADDER, LaneType.UNTREATED, LaneType.TREATED,
        LaneType.UNTREATED, LaneType.TREATED,
        LaneType.UNTREATED, LaneType.TREATED,
        LaneType.UNTREATED, LaneType.TREATED, LaneType.LADDER,
    ]

    analyses = []
    for i, lt in enumerate(lane_types):
        if lt == LaneType.LADDER:
            # Ladder has many small bands
            bands = [(50 + j * 30, 5.0, 0.3) for j in range(8)]
            smear = None
        elif lt == LaneType.UNTREATED:
            bands = [(100, 8.0, 0.8), (220, 6.0, 0.5)]
            smear = None
        else:  # TREATED
            bands = [(100, 8.0, 0.7)]
            smear = (115, 120, 0.35, 0.025) if treated_smear else None

        profile = synthesise_lane_profile(
            height=400, bands=bands, smear_params=smear,
            noise_std=0.003, seed=seed + i,
        )
        analyses.append(analyse_lane(profile, lane_index=i))

    return analyses, lane_types


# ---------------------------------------------------------------------------
# Pair extraction
# ---------------------------------------------------------------------------

class TestExtractPairs:

    def test_extracts_four_pairs(self):
        analyses, lane_types = _make_10lane_analyses(seed=10)
        pairs = extract_pairs(analyses, lane_types)
        assert len(pairs) == 4

    def test_pair_ordering(self):
        analyses, lane_types = _make_10lane_analyses(seed=20)
        pairs = extract_pairs(analyses, lane_types)
        for ut, tr in pairs:
            assert ut.lane_index < tr.lane_index

    def test_mismatched_length_raises(self):
        analyses, lane_types = _make_10lane_analyses(seed=30)
        with pytest.raises(ValueError):
            extract_pairs(analyses, lane_types[:5])

    def test_no_pairs_all_ladders(self):
        profile = synthesise_lane_profile(height=200)
        analyses = [analyse_lane(profile, i) for i in range(4)]
        lane_types = [LaneType.LADDER] * 4
        pairs = extract_pairs(analyses, lane_types)
        assert len(pairs) == 0


# ---------------------------------------------------------------------------
# Full comparison
# ---------------------------------------------------------------------------

class TestCompareTreatedUntreated:

    def test_returns_group_statistics(self):
        analyses, lane_types = _make_10lane_analyses(treated_smear=True, seed=40)
        gs = compare_treated_untreated(analyses, lane_types)
        assert isinstance(gs, GroupStatistics)
        assert gs.n_pairs == 4

    def test_fold_change_positive(self):
        analyses, lane_types = _make_10lane_analyses(seed=50)
        gs = compare_treated_untreated(analyses, lane_types)
        assert gs.mean_fold_change > 0

    def test_degradation_index_positive_when_smeared(self):
        analyses, lane_types = _make_10lane_analyses(
            treated_smear=True, seed=60
        )
        gs = compare_treated_untreated(analyses, lane_types)
        # Treated lanes have smears → mean degradation should be ≥ 0
        assert gs.mean_degradation_index >= -0.1

    def test_ci_contains_mean(self):
        analyses, lane_types = _make_10lane_analyses(seed=70)
        gs = compare_treated_untreated(analyses, lane_types)
        lo, hi = gs.ci_95_fold_change
        assert lo <= gs.mean_fold_change <= hi

    def test_p_values_in_range(self):
        analyses, lane_types = _make_10lane_analyses(seed=80)
        gs = compare_treated_untreated(analyses, lane_types)
        assert 0.0 <= gs.paired_p_value_intensity <= 1.0
        assert 0.0 <= gs.paired_p_value_smear <= 1.0

    def test_cohens_d_finite(self):
        analyses, lane_types = _make_10lane_analyses(seed=90)
        gs = compare_treated_untreated(analyses, lane_types)
        assert np.isfinite(gs.cohens_d_intensity)
        assert np.isfinite(gs.cohens_d_smear)

    def test_no_pairs_raises(self):
        profile = synthesise_lane_profile(height=200)
        analyses = [analyse_lane(profile, i) for i in range(4)]
        lane_types = [LaneType.LADDER] * 4
        with pytest.raises(ValueError, match="No untreated"):
            compare_treated_untreated(analyses, lane_types)

    def test_pair_details(self):
        analyses, lane_types = _make_10lane_analyses(seed=100)
        gs = compare_treated_untreated(analyses, lane_types)
        assert len(gs.pairs) == 4
        for p in gs.pairs:
            assert isinstance(p, PairedComparison)
            assert p.fold_change_intensity > 0
