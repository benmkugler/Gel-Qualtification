"""
Quantification and Normalisation Utilities.

Provides integrated-intensity quantification, lane-to-lane normalisation
(e.g., relative to ladder or total-intensity), and rolling-ball baseline
correction for profile-level data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

from .band_detection import LaneAnalysis


# ---------------------------------------------------------------------------
# Normalisation strategies
# ---------------------------------------------------------------------------

def normalise_to_total(analyses: List[LaneAnalysis]) -> Dict[int, float]:
    """Compute per-lane normalisation factors relative to mean total intensity.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        Lane analyses (must contain at least one non-zero total).

    Returns
    -------
    Dict[int, float]
        ``{lane_index: normalisation_factor}`` where the factor scales each
        lane so that the mean total intensity across all lanes equals 1.0.
    """
    totals = np.array([a.total_intensity for a in analyses])
    mean_total = totals.mean()
    if mean_total <= 0:
        return {a.lane_index: 1.0 for a in analyses}
    return {a.lane_index: float(a.total_intensity / mean_total) for a in analyses}


def normalise_to_reference(
    analyses: List[LaneAnalysis],
    reference_index: int,
) -> Dict[int, float]:
    """Normalise all lane intensities relative to a reference lane.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        Lane analyses.
    reference_index : int
        Lane index to use as normalisation reference (value → 1.0).

    Returns
    -------
    Dict[int, float]
        ``{lane_index: fold_change}`` relative to the reference lane.

    Raises
    ------
    ValueError
        If reference_index is not found among the analyses.
    """
    ref = None
    for a in analyses:
        if a.lane_index == reference_index:
            ref = a
            break
    if ref is None:
        raise ValueError(f"Reference lane {reference_index} not found.")
    if ref.total_intensity <= 0:
        return {a.lane_index: 0.0 for a in analyses}
    return {
        a.lane_index: float(a.total_intensity / ref.total_intensity)
        for a in analyses
    }


# ---------------------------------------------------------------------------
# Summary table generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantificationRow:
    """Single row of the quantification summary table.

    Attributes
    ----------
    lane_index : int
    lane_label : str
    n_bands : int
    n_smears : int
    total_band_intensity : float
    total_smear_intensity : float
    total_intensity : float
    band_fraction : float
    smear_fraction : float
    normalised_intensity : float
    """
    lane_index: int
    lane_label: str
    n_bands: int
    n_smears: int
    total_band_intensity: float
    total_smear_intensity: float
    total_intensity: float
    band_fraction: float
    smear_fraction: float
    normalised_intensity: float


def build_summary_table(
    analyses: List[LaneAnalysis],
    labels: Optional[List[str]] = None,
    norm_factors: Optional[Dict[int, float]] = None,
) -> List[QuantificationRow]:
    """Assemble a publication-ready summary table from lane analyses.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        Per-lane analyses.
    labels : Optional[List[str]]
        Human-readable lane labels; defaults to "Lane {i+1}".
    norm_factors : Optional[Dict[int, float]]
        Pre-computed normalisation factors; if *None*, normalise to total.

    Returns
    -------
    List[QuantificationRow]
    """
    if labels is None:
        labels = [f"Lane {a.lane_index + 1}" for a in analyses]
    if norm_factors is None:
        norm_factors = normalise_to_total(analyses)

    rows: List[QuantificationRow] = []
    for a, lbl in zip(analyses, labels):
        rows.append(QuantificationRow(
            lane_index=a.lane_index,
            lane_label=lbl,
            n_bands=len(a.bands),
            n_smears=len(a.smears),
            total_band_intensity=a.total_band_intensity,
            total_smear_intensity=a.total_smear_intensity,
            total_intensity=a.total_intensity,
            band_fraction=a.band_fraction,
            smear_fraction=a.smear_fraction,
            normalised_intensity=norm_factors.get(a.lane_index, 1.0),
        ))
    return rows
