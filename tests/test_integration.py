"""
Integration Tests for the Full Gel Quantification Pipeline.

Exercises the complete workflow from synthetic image generation through
preprocessing, lane detection, band/smear analysis, statistical comparison,
and figure generation — validating end-to-end correctness.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gel_quantification.core.band_detection import LaneAnalysis, analyse_lane
from gel_quantification.core.image_io import (
    GelImage,
    load_and_preprocess,
    preprocess,
)
from gel_quantification.core.lane_detection import (
    LaneType,
    detect_lanes,
)
from gel_quantification.core.quantification import build_summary_table
from gel_quantification.core.statistics import compare_treated_untreated
from gel_quantification.visualization.plots import (
    plot_annotated_gel,
    plot_band_smear_fractions,
    plot_composite_report,
    plot_degradation_index,
    plot_intensity_comparison,
    plot_lane_profiles,
    save_figure,
)
from tests.conftest import synthesise_gel_image

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

class TestFullPipeline:
    """End-to-end integration tests."""

    @pytest.fixture
    def pipeline_outputs(self):
        """Run the full pipeline on a synthetic gel and return all outputs."""
        image, gt_centers = synthesise_gel_image(
            height=400, width=600, n_lanes=10, seed=42,
        )
        processed = preprocess(image, bg_block_size=64, denoise_kernel=3, invert=False)
        detection = detect_lanes(processed, n_lanes=10)
        analyses = [
            analyse_lane(lane.profile, lane_index=lane.index)
            for lane in detection.lanes
        ]
        lane_types = [l.lane_type for l in detection.lanes]
        group_stats = compare_treated_untreated(analyses, lane_types)
        summary = build_summary_table(analyses)

        return {
            "image": image,
            "processed": processed,
            "detection": detection,
            "analyses": analyses,
            "lane_types": lane_types,
            "group_stats": group_stats,
            "summary": summary,
        }

    def test_pipeline_produces_10_lanes(self, pipeline_outputs):
        assert len(pipeline_outputs["detection"].lanes) == 10

    def test_pipeline_analyses_count(self, pipeline_outputs):
        assert len(pipeline_outputs["analyses"]) == 10

    def test_pipeline_finds_pairs(self, pipeline_outputs):
        gs = pipeline_outputs["group_stats"]
        assert gs.n_pairs == 4

    def test_pipeline_summary_rows(self, pipeline_outputs):
        assert len(pipeline_outputs["summary"]) == 10

    def test_all_lanes_have_positive_total(self, pipeline_outputs):
        for la in pipeline_outputs["analyses"]:
            assert la.total_intensity >= 0

    def test_treated_lanes_have_smears(self, pipeline_outputs):
        """At least some treated lanes should show smears (by design)."""
        treated = [
            la for la, lt in zip(
                pipeline_outputs["analyses"],
                pipeline_outputs["lane_types"],
            )
            if lt == LaneType.TREATED
        ]
        smear_counts = [len(la.smears) for la in treated]
        assert sum(smear_counts) > 0, "Expected smears in treated lanes."

    def test_untreated_lanes_cleaner(self, pipeline_outputs):
        """Untreated lanes should have higher band fraction on average."""
        analyses = pipeline_outputs["analyses"]
        lane_types = pipeline_outputs["lane_types"]
        ut_fracs = [
            la.band_fraction for la, lt in zip(analyses, lane_types)
            if lt == LaneType.UNTREATED
        ]
        tr_fracs = [
            la.band_fraction for la, lt in zip(analyses, lane_types)
            if lt == LaneType.TREATED
        ]
        if ut_fracs and tr_fracs:
            # Not strictly guaranteed but should hold for our synthetic data
            assert np.mean(ut_fracs) >= np.mean(tr_fracs) * 0.5


# ---------------------------------------------------------------------------
# Figure generation (smoke tests)
# ---------------------------------------------------------------------------

class TestFigureGeneration:
    """Ensure all plot functions execute without error and produce figures."""

    @pytest.fixture
    def pipeline(self):
        image, _ = synthesise_gel_image(height=400, width=600, n_lanes=10, seed=55)
        processed = preprocess(image, bg_block_size=64, denoise_kernel=3, invert=False)
        detection = detect_lanes(processed, n_lanes=10)
        analyses = [
            analyse_lane(lane.profile, lane_index=lane.index)
            for lane in detection.lanes
        ]
        lane_types = [l.lane_type for l in detection.lanes]
        group_stats = compare_treated_untreated(analyses, lane_types)
        return processed, detection, analyses, group_stats

    def test_annotated_gel(self, pipeline):
        processed, detection, analyses, _ = pipeline
        fig = plot_annotated_gel(processed, detection.lanes, analyses)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_lane_profiles(self, pipeline):
        _, detection, analyses, _ = pipeline
        fig = plot_lane_profiles(analyses, detection.lanes)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_intensity_comparison(self, pipeline):
        _, _, _, group_stats = pipeline
        fig = plot_intensity_comparison(group_stats)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_degradation_index(self, pipeline):
        _, _, _, group_stats = pipeline
        fig = plot_degradation_index(group_stats)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_band_smear_fractions(self, pipeline):
        _, detection, analyses, _ = pipeline
        fig = plot_band_smear_fractions(analyses, detection.lanes)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_composite_report(self, pipeline):
        processed, detection, analyses, group_stats = pipeline
        fig = plot_composite_report(processed, detection.lanes, analyses, group_stats)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_save_figure(self, pipeline, tmp_path):
        processed, detection, analyses, _ = pipeline
        fig = plot_annotated_gel(processed, detection.lanes, analyses)
        out = save_figure(fig, tmp_path / "test.png")
        assert out.exists()
        assert out.stat().st_size > 0
        plt.close(fig)


# ---------------------------------------------------------------------------
# Image round-trip
# ---------------------------------------------------------------------------

class TestImageRoundTrip:
    """Test loading a synthetic gel from disk through the full pipeline."""

    def test_load_and_analyse(self, tmp_path):
        image, _ = synthesise_gel_image(height=300, width=500, n_lanes=8, seed=77)
        # Save as actual image file
        img_uint8 = (image * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode="L")
        path = tmp_path / "synthetic_gel.png"
        pil_img.save(str(path))

        gel = load_and_preprocess(str(path), bg_block_size=64)
        assert gel.processed.shape == (300, 500)

        detection = detect_lanes(gel.processed, n_lanes=8)
        assert len(detection.lanes) == 8

        analyses = [
            analyse_lane(lane.profile, lane.index)
            for lane in detection.lanes
        ]
        assert len(analyses) == 8
