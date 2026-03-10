"""
Tests for gel_quantification.core.quantification

Validates normalisation strategies and summary-table generation.
"""

from __future__ import annotations

import numpy as np
import pytest

from gel_quantification.core.band_detection import LaneAnalysis, analyse_lane
from gel_quantification.core.quantification import (
    QuantificationRow,
    build_summary_table,
    normalise_to_reference,
    normalise_to_total,
)
from tests.conftest import synthesise_lane_profile


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_analyses(n: int = 4, seed: int = 0) -> list:
    """Generate a set of LaneAnalysis objects with varied intensities."""
    analyses = []
    rng = np.random.RandomState(seed)
    for i in range(n):
        amp = 0.3 + rng.rand() * 0.6
        profile = synthesise_lane_profile(
            height=300,
            bands=[(100, 8.0, amp)],
            smear_params=None,
            noise_std=0.003,
            seed=seed + i,
        )
        analyses.append(analyse_lane(profile, lane_index=i))
    return analyses


# ---------------------------------------------------------------------------
# Normalise to total
# ---------------------------------------------------------------------------

class TestNormaliseToTotal:

    def test_mean_factor_close_to_one(self):
        analyses = _make_analyses(5, seed=10)
        factors = normalise_to_total(analyses)
        mean_factor = np.mean(list(factors.values()))
        assert abs(mean_factor - 1.0) < 0.3

    def test_zero_intensity_handling(self):
        profile = np.full(100, 0.0)
        la = analyse_lane(profile, lane_index=0)
        factors = normalise_to_total([la])
        assert factors[0] == 1.0  # Fallback


# ---------------------------------------------------------------------------
# Normalise to reference
# ---------------------------------------------------------------------------

class TestNormaliseToReference:

    def test_reference_equals_one(self):
        analyses = _make_analyses(4, seed=20)
        factors = normalise_to_reference(analyses, reference_index=0)
        assert abs(factors[0] - 1.0) < 1e-9

    def test_invalid_reference_raises(self):
        analyses = _make_analyses(3, seed=30)
        with pytest.raises(ValueError):
            normalise_to_reference(analyses, reference_index=99)

    def test_relative_ordering(self):
        analyses = _make_analyses(3, seed=40)
        factors = normalise_to_reference(analyses, reference_index=1)
        # All factors should be positive
        for v in factors.values():
            assert v >= 0


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

class TestBuildSummaryTable:

    def test_correct_row_count(self):
        analyses = _make_analyses(5, seed=50)
        rows = build_summary_table(analyses)
        assert len(rows) == 5

    def test_row_types(self):
        analyses = _make_analyses(3, seed=60)
        rows = build_summary_table(analyses)
        for r in rows:
            assert isinstance(r, QuantificationRow)

    def test_custom_labels(self):
        analyses = _make_analyses(2, seed=70)
        labels = ["Control", "Treatment"]
        rows = build_summary_table(analyses, labels=labels)
        assert rows[0].lane_label == "Control"
        assert rows[1].lane_label == "Treatment"

    def test_normalised_intensity_present(self):
        analyses = _make_analyses(4, seed=80)
        rows = build_summary_table(analyses)
        for r in rows:
            assert r.normalised_intensity > 0
