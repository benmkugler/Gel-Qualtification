"""
Statistical Comparison of Treated versus Untreated Samples.

Performs paired and unpaired hypothesis testing on densitometric
measurements extracted from alternating untreated / treated gel lanes.
Reports effect sizes, confidence intervals, and degradation indices
suitable for publication-quality statistical analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .band_detection import LaneAnalysis
from .lane_detection import LaneType


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairedComparison:
    """Result of a single paired comparison (one untreated ↔ treated pair).

    Attributes
    ----------
    pair_index : int
        0-based pair ordinal.
    untreated_lane : int
        Lane index of the untreated sample.
    treated_lane : int
        Lane index of the treated sample.
    untreated_total : float
        Total integrated intensity of untreated lane.
    treated_total : float
        Total integrated intensity of treated lane.
    untreated_band_frac : float
        Fraction of intensity in discrete bands (untreated).
    treated_band_frac : float
        Fraction of intensity in discrete bands (treated).
    untreated_smear_frac : float
        Fraction of intensity in smears (untreated).
    treated_smear_frac : float
        Fraction of intensity in smears (treated).
    fold_change_intensity : float
        treated_total / untreated_total  (>1 = gain, <1 = loss).
    degradation_index : float
        Relative increase in smear fraction: treated_smear_frac − untreated_smear_frac.
    """
    pair_index: int
    untreated_lane: int
    treated_lane: int
    untreated_total: float
    treated_total: float
    untreated_band_frac: float
    treated_band_frac: float
    untreated_smear_frac: float
    treated_smear_frac: float
    fold_change_intensity: float
    degradation_index: float


@dataclass(frozen=True)
class GroupStatistics:
    """Aggregate statistics across all untreated ↔ treated pairs.

    Attributes
    ----------
    n_pairs : int
        Number of paired samples.
    mean_fold_change : float
        Mean intensity fold-change (treated / untreated).
    std_fold_change : float
        Standard deviation of fold-change.
    mean_degradation_index : float
        Mean degradation index.
    std_degradation_index : float
        Standard deviation of degradation index.
    paired_t_stat_intensity : float
        Paired t-statistic for total intensity.
    paired_p_value_intensity : float
        Two-sided p-value for total intensity comparison.
    paired_t_stat_smear : float
        Paired t-statistic for smear fraction.
    paired_p_value_smear : float
        Two-sided p-value for smear fraction comparison.
    wilcoxon_stat_intensity : Optional[float]
        Wilcoxon signed-rank statistic (None if n < 6).
    wilcoxon_p_intensity : Optional[float]
        Wilcoxon p-value (None if n < 6).
    cohens_d_intensity : float
        Cohen's d effect size for total intensity.
    cohens_d_smear : float
        Cohen's d effect size for smear fraction.
    ci_95_fold_change : Tuple[float, float]
        95 % confidence interval for mean fold-change.
    ci_95_degradation : Tuple[float, float]
        95 % CI for mean degradation index.
    pairs : List[PairedComparison]
        Individual pair-level results.
    """
    n_pairs: int
    mean_fold_change: float
    std_fold_change: float
    mean_degradation_index: float
    std_degradation_index: float
    paired_t_stat_intensity: float
    paired_p_value_intensity: float
    paired_t_stat_smear: float
    paired_p_value_smear: float
    wilcoxon_stat_intensity: Optional[float]
    wilcoxon_p_intensity: Optional[float]
    cohens_d_intensity: float
    cohens_d_smear: float
    ci_95_fold_change: Tuple[float, float]
    ci_95_degradation: Tuple[float, float]
    pairs: List[PairedComparison]


# ---------------------------------------------------------------------------
# Pair extraction
# ---------------------------------------------------------------------------

def extract_pairs(
    analyses: List[LaneAnalysis],
    lane_types: List[LaneType],
) -> List[Tuple[LaneAnalysis, LaneAnalysis]]:
    """Extract paired (untreated, treated) lane analyses.

    Pairs are formed by matching consecutive untreated → treated lanes
    (excluding ladder lanes).

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        All lane analyses, ordered by lane index.
    lane_types : List[LaneType]
        Lane type labels matching each analysis.

    Returns
    -------
    List[Tuple[LaneAnalysis, LaneAnalysis]]
        List of (untreated, treated) pairs.

    Raises
    ------
    ValueError
        If lane_types length does not match analyses or pairing fails.
    """
    if len(analyses) != len(lane_types):
        raise ValueError("analyses and lane_types must have equal length.")

    # Collect non-ladder lanes in order
    sample_lanes = [
        (a, lt) for a, lt in zip(analyses, lane_types)
        if lt != LaneType.LADDER
    ]

    pairs: List[Tuple[LaneAnalysis, LaneAnalysis]] = []
    i = 0
    while i < len(sample_lanes) - 1:
        a_ut, lt_ut = sample_lanes[i]
        a_tr, lt_tr = sample_lanes[i + 1]
        if lt_ut == LaneType.UNTREATED and lt_tr == LaneType.TREATED:
            pairs.append((a_ut, a_tr))
            i += 2
        else:
            i += 1
    return pairs


# ---------------------------------------------------------------------------
# Helper: confidence interval
# ---------------------------------------------------------------------------

def _ci_95(values: NDArray[np.float64]) -> Tuple[float, float]:
    """Compute 95 % CI for the mean using the t-distribution."""
    n = len(values)
    if n < 2:
        m = float(values.mean()) if n else 0.0
        return (m, m)
    m = float(values.mean())
    se = float(stats.sem(values))
    h = se * float(stats.t.ppf(0.975, n - 1))
    return (m - h, m + h)


def _cohens_d(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Compute Cohen's d for paired samples."""
    diff = a - b
    d_mean = diff.mean()
    d_std = diff.std(ddof=1)
    if d_std == 0:
        return 0.0
    return float(d_mean / d_std)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compare_treated_untreated(
    analyses: List[LaneAnalysis],
    lane_types: List[LaneType],
) -> GroupStatistics:
    """Perform comprehensive statistical comparison of treated vs. untreated lanes.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        All lane analyses (including ladders).
    lane_types : List[LaneType]
        Lane type labels.

    Returns
    -------
    GroupStatistics
        Full statistical summary.

    Raises
    ------
    ValueError
        If no valid pairs are found.
    """
    pairs_raw = extract_pairs(analyses, lane_types)
    if not pairs_raw:
        raise ValueError("No untreated/treated pairs could be extracted.")

    pair_results: List[PairedComparison] = []
    ut_totals: List[float] = []
    tr_totals: List[float] = []
    ut_smear_fracs: List[float] = []
    tr_smear_fracs: List[float] = []

    for idx, (ut, tr) in enumerate(pairs_raw):
        fc = tr.total_intensity / ut.total_intensity if ut.total_intensity > 0 else 0.0
        deg = tr.smear_fraction - ut.smear_fraction
        pair_results.append(PairedComparison(
            pair_index=idx,
            untreated_lane=ut.lane_index,
            treated_lane=tr.lane_index,
            untreated_total=ut.total_intensity,
            treated_total=tr.total_intensity,
            untreated_band_frac=ut.band_fraction,
            treated_band_frac=tr.band_fraction,
            untreated_smear_frac=ut.smear_fraction,
            treated_smear_frac=tr.smear_fraction,
            fold_change_intensity=fc,
            degradation_index=deg,
        ))
        ut_totals.append(ut.total_intensity)
        tr_totals.append(tr.total_intensity)
        ut_smear_fracs.append(ut.smear_fraction)
        tr_smear_fracs.append(tr.smear_fraction)

    ut_arr = np.array(ut_totals)
    tr_arr = np.array(tr_totals)
    ut_sf = np.array(ut_smear_fracs)
    tr_sf = np.array(tr_smear_fracs)
    fc_arr = np.array([p.fold_change_intensity for p in pair_results])
    deg_arr = np.array([p.degradation_index for p in pair_results])

    n = len(pair_results)

    # Paired t-tests
    if n >= 2:
        t_int, p_int = stats.ttest_rel(tr_arr, ut_arr)
        t_sm, p_sm = stats.ttest_rel(tr_sf, ut_sf)
    else:
        t_int, p_int = 0.0, 1.0
        t_sm, p_sm = 0.0, 1.0

    # Wilcoxon signed-rank (requires n ≥ 6 for meaningful result)
    wilcox_stat: Optional[float] = None
    wilcox_p: Optional[float] = None
    if n >= 6:
        try:
            w_res = stats.wilcoxon(tr_arr, ut_arr)
            wilcox_stat = float(w_res.statistic)
            wilcox_p = float(w_res.pvalue)
        except ValueError:
            pass

    return GroupStatistics(
        n_pairs=n,
        mean_fold_change=float(fc_arr.mean()),
        std_fold_change=float(fc_arr.std(ddof=1)) if n > 1 else 0.0,
        mean_degradation_index=float(deg_arr.mean()),
        std_degradation_index=float(deg_arr.std(ddof=1)) if n > 1 else 0.0,
        paired_t_stat_intensity=float(t_int),
        paired_p_value_intensity=float(p_int),
        paired_t_stat_smear=float(t_sm),
        paired_p_value_smear=float(p_sm),
        wilcoxon_stat_intensity=wilcox_stat,
        wilcoxon_p_intensity=wilcox_p,
        cohens_d_intensity=_cohens_d(tr_arr, ut_arr) if n >= 2 else 0.0,
        cohens_d_smear=_cohens_d(tr_sf, ut_sf) if n >= 2 else 0.0,
        ci_95_fold_change=_ci_95(fc_arr),
        ci_95_degradation=_ci_95(deg_arr),
        pairs=pair_results,
    )
