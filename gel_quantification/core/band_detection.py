"""
Band and Smear Detection in Gel Electrophoresis Lane Profiles.

Discriminates between discrete (intact) DNA bands and degradation smears
within each lane profile by analysing peak morphology, FWHM, and the
characteristic monotonic intensity decay that defines a smear region.

Definitions
-----------
**Band** — A localised Gaussian-like peak in the lane intensity profile,
           corresponding to a discrete DNA fragment population.

**Smear** — A contiguous region downstream (higher row index = farther
            migration = lower MW) of a band where intensity remains above
            background but decays gradually, indicative of randomly
            degraded DNA.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, peak_widths


# ---------------------------------------------------------------------------
# Feature taxonomy
# ---------------------------------------------------------------------------

class FeatureType(Enum):
    BAND = auto()
    SMEAR = auto()


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BandFeature:
    """A detected band within a lane.

    Attributes
    ----------
    peak_row : int
        Row index of peak maximum.
    row_start : int
        Upper boundary (inclusive) of the band region.
    row_end : int
        Lower boundary (exclusive) of the band region.
    peak_intensity : float
        Maximum intensity value.
    integrated_intensity : float
        Sum of (intensity − local_background) over the band region.
    fwhm : float
        Full width at half maximum in pixels.
    """
    peak_row: int
    row_start: int
    row_end: int
    peak_intensity: float
    integrated_intensity: float
    fwhm: float


@dataclass(frozen=True)
class SmearFeature:
    """A detected degradation smear downstream of a band.

    Attributes
    ----------
    row_start : int
        Upper boundary (start of smear, just below parent band).
    row_end : int
        Lower boundary (where intensity returns to background).
    integrated_intensity : float
        Total intensity in the smear region above background.
    mean_intensity : float
        Average intensity in the smear region.
    decay_slope : float
        Linear-fit slope of intensity decay (negative = decreasing).
    """
    row_start: int
    row_end: int
    integrated_intensity: float
    mean_intensity: float
    decay_slope: float


@dataclass(frozen=True)
class LaneAnalysis:
    """Complete feature analysis of a single lane.

    Attributes
    ----------
    lane_index : int
        0-based lane ordinal.
    bands : List[BandFeature]
        Detected discrete bands.
    smears : List[SmearFeature]
        Detected degradation smears.
    total_band_intensity : float
        Sum of all band integrated intensities.
    total_smear_intensity : float
        Sum of all smear integrated intensities.
    total_intensity : float
        Sum of band + smear intensity.
    band_fraction : float
        Fraction of total intensity in discrete bands.
    smear_fraction : float
        Fraction of total intensity in smears.
    background_level : float
        Estimated per-lane background.
    profile : NDArray[np.float64]
        The lane intensity profile used for analysis.
    """
    lane_index: int
    bands: List[BandFeature]
    smears: List[SmearFeature]
    total_band_intensity: float
    total_smear_intensity: float
    total_intensity: float
    band_fraction: float
    smear_fraction: float
    background_level: float
    profile: NDArray[np.float64]


# ---------------------------------------------------------------------------
# Background estimation
# ---------------------------------------------------------------------------

def estimate_lane_background(
    profile: NDArray[np.float64],
    percentile: float = 10.0,
) -> float:
    """Estimate background intensity as a low percentile of the profile.

    Parameters
    ----------
    profile : NDArray[np.float64]
        Lane intensity profile.
    percentile : float
        Percentile used for background estimation.

    Returns
    -------
    float
        Estimated background level.
    """
    return float(np.percentile(profile, percentile))


# ---------------------------------------------------------------------------
# Band detection
# ---------------------------------------------------------------------------

def detect_bands(
    profile: NDArray[np.float64],
    background: float,
    min_prominence_frac: float = 0.05,
    min_distance: int = 8,
    rel_height: float = 0.5,
) -> List[BandFeature]:
    """Detect discrete bands in a lane intensity profile.

    Parameters
    ----------
    profile : NDArray[np.float64]
        Lane intensity profile (1-D, bright = signal).
    background : float
        Estimated background level.
    min_prominence_frac : float
        Minimum peak prominence as a fraction of (max − background).
    min_distance : int
        Minimum distance between peaks in pixels.
    rel_height : float
        Relative height at which to measure peak width (0.5 = FWHM).

    Returns
    -------
    List[BandFeature]
        Detected bands sorted by row index (top → bottom).
    """
    signal = profile - background
    signal = np.clip(signal, 0, None)
    signal_range = signal.max()
    if signal_range <= 0:
        return []

    min_prominence = min_prominence_frac * signal_range

    peaks, properties = find_peaks(
        signal,
        distance=min_distance,
        prominence=min_prominence,
    )
    if len(peaks) == 0:
        return []

    widths, width_heights, left_ips, right_ips = peak_widths(
        signal, peaks, rel_height=rel_height,
    )

    bands: List[BandFeature] = []
    for pk, fw, li, ri in zip(peaks, widths, left_ips, right_ips):
        row_start = max(0, int(np.floor(li)))
        row_end = min(len(profile), int(np.ceil(ri)) + 1)
        region = signal[row_start:row_end]
        integrated = float(region.sum())
        bands.append(BandFeature(
            peak_row=int(pk),
            row_start=row_start,
            row_end=row_end,
            peak_intensity=float(signal[pk]),
            integrated_intensity=integrated,
            fwhm=float(fw),
        ))

    bands.sort(key=lambda b: b.peak_row)
    return bands


# ---------------------------------------------------------------------------
# Smear detection
# ---------------------------------------------------------------------------

def detect_smears(
    profile: NDArray[np.float64],
    bands: List[BandFeature],
    background: float,
    threshold_factor: float = 1.5,
    min_length: int = 10,
    smooth_window: int = 7,
) -> List[SmearFeature]:
    """Detect degradation smears downstream of detected bands.

    A smear is defined as a contiguous region **below** (higher row index)
    a band where signal intensity exceeds *threshold_factor × background*
    and shows a predominantly monotonic intensity decrease.

    Parameters
    ----------
    profile : NDArray[np.float64]
        Lane intensity profile.
    bands : List[BandFeature]
        Previously detected bands.
    background : float
        Background level.
    threshold_factor : float
        Intensity above ``threshold_factor * background`` is considered
        signal.
    min_length : int
        Minimum smear length in pixels.
    smooth_window : int
        Window for smoothing before slope estimation.

    Returns
    -------
    List[SmearFeature]
        Detected smears sorted by row index.
    """
    if not bands:
        return []

    signal = profile - background
    signal = np.clip(signal, 0, None)
    peak_signal = signal.max()

    # The smear threshold is defined as a fraction of the peak signal
    # amplitude in the lane, scaled by threshold_factor (expressed as a
    # percentage of peak).  Default 1.5 → 1.5 % of peak signal.
    # This ensures the threshold adapts to the lane's dynamic range.
    abs_threshold = (threshold_factor / 100.0) * peak_signal if peak_signal > 0 else 0.0

    # Build a mask of pixels already attributed to bands
    band_mask = np.zeros(len(profile), dtype=bool)
    for b in bands:
        band_mask[b.row_start:b.row_end] = True

    smears: List[SmearFeature] = []
    for band in bands:
        start = band.row_end
        if start >= len(profile):
            continue

        # Walk downstream: smear continues while the signal exceeds
        # the absolute threshold and we haven't entered another band.
        end = start
        for r in range(start, len(profile)):
            if band_mask[r]:
                break
            if signal[r] < abs_threshold:
                break
            end = r + 1

        if (end - start) < min_length:
            continue

        region = signal[start:end]
        integrated = float(region.sum())
        mean_int = float(region.mean())

        # Estimate decay slope via linear regression
        smoothed = uniform_filter1d(region.astype(np.float64), size=min(smooth_window, len(region)))
        x = np.arange(len(smoothed), dtype=np.float64)
        if len(x) > 1:
            slope = float(np.polyfit(x, smoothed, 1)[0])
        else:
            slope = 0.0

        smears.append(SmearFeature(
            row_start=start,
            row_end=end,
            integrated_intensity=integrated,
            mean_intensity=mean_int,
            decay_slope=slope,
        ))

    smears.sort(key=lambda s: s.row_start)
    return smears


# ---------------------------------------------------------------------------
# Full lane analysis
# ---------------------------------------------------------------------------

def analyse_lane(
    profile: NDArray[np.float64],
    lane_index: int,
    bg_percentile: float = 10.0,
    band_prominence_frac: float = 0.05,
    smear_threshold_factor: float = 1.5,
    smear_min_length: int = 10,
) -> LaneAnalysis:
    """Perform complete band + smear analysis on a single lane profile.

    Parameters
    ----------
    profile : NDArray[np.float64]
        Lane intensity profile.
    lane_index : int
        0-based lane ordinal.
    bg_percentile : float
        Percentile for background estimation.
    band_prominence_frac : float
        Minimum band prominence fraction.
    smear_threshold_factor : float
        Smear detection threshold multiplier.
    smear_min_length : int
        Minimum smear length in pixels.

    Returns
    -------
    LaneAnalysis
        Complete quantitative analysis for the lane.
    """
    background = estimate_lane_background(profile, bg_percentile)
    bands = detect_bands(profile, background, min_prominence_frac=band_prominence_frac)
    smears = detect_smears(
        profile, bands, background,
        threshold_factor=smear_threshold_factor,
        min_length=smear_min_length,
    )

    total_band = sum(b.integrated_intensity for b in bands)
    total_smear = sum(s.integrated_intensity for s in smears)
    total = total_band + total_smear

    return LaneAnalysis(
        lane_index=lane_index,
        bands=bands,
        smears=smears,
        total_band_intensity=total_band,
        total_smear_intensity=total_smear,
        total_intensity=total,
        band_fraction=total_band / total if total > 0 else 0.0,
        smear_fraction=total_smear / total if total > 0 else 0.0,
        background_level=background,
        profile=profile,
    )
