"""
Lane Detection for Gel Electrophoresis Images.

Identifies individual lanes in a preprocessed gel image using vertical
intensity projection and peak-finding.  Supports both automatic detection
and manual override.

Typical gel layout assumed: 10 lanes with molecular-weight ladders at each
edge and alternating untreated / treated sample lanes between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks, savgol_filter


# ---------------------------------------------------------------------------
# Lane type taxonomy
# ---------------------------------------------------------------------------

class LaneType(Enum):
    """Semantic classification for a gel lane."""
    LADDER = auto()
    UNTREATED = auto()
    TREATED = auto()


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lane:
    """Single detected lane within a gel image.

    Attributes
    ----------
    index : int
        0-based lane ordinal (left → right).
    x_start : int
        Left pixel boundary (inclusive).
    x_end : int
        Right pixel boundary (exclusive).
    x_center : int
        Centre x-coordinate.
    lane_type : LaneType
        Semantic label.
    profile : NDArray[np.float64]
        Vertical intensity profile (mean intensity at each row within the
        lane boundaries), length = image height.
    """
    index: int
    x_start: int
    x_end: int
    x_center: int
    lane_type: LaneType
    profile: NDArray[np.float64]


@dataclass(frozen=True)
class LaneDetectionResult:
    """Aggregated output of lane detection.

    Attributes
    ----------
    lanes : List[Lane]
        Detected lanes sorted left → right.
    vertical_projection : NDArray[np.float64]
        Column-wise mean intensity used for peak detection.
    """
    lanes: List[Lane]
    vertical_projection: NDArray[np.float64]


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------

def compute_vertical_projection(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute column-wise mean intensity (vertical projection profile).

    Parameters
    ----------
    image : NDArray[np.float64]
        Preprocessed gel image (bright bands).

    Returns
    -------
    NDArray[np.float64]
        1-D array of length ``image.shape[1]``.
    """
    return image.mean(axis=0)


def smooth_projection(
    projection: NDArray[np.float64],
    window_length: int = 31,
    polyorder: int = 3,
) -> NDArray[np.float64]:
    """Smooth the vertical projection with a Savitzky–Golay filter.

    Parameters
    ----------
    projection : NDArray[np.float64]
        Raw vertical projection.
    window_length : int
        Savgol window (must be odd and > polyorder).
    polyorder : int
        Polynomial order.

    Returns
    -------
    NDArray[np.float64]
        Smoothed projection.
    """
    wl = min(window_length, len(projection))
    if wl % 2 == 0:
        wl -= 1
    if wl <= polyorder:
        return projection.copy()
    return savgol_filter(projection, wl, polyorder)


def detect_lane_centers(
    projection: NDArray[np.float64],
    n_lanes: int = 10,
    min_distance_frac: float = 0.04,
) -> NDArray[np.intp]:
    """Locate lane centres as peaks in the smoothed vertical projection.

    Falls back to equidistant placement when peak-finding cannot resolve
    the expected number of lanes.

    Parameters
    ----------
    projection : NDArray[np.float64]
        Smoothed vertical projection.
    n_lanes : int
        Expected number of lanes.
    min_distance_frac : float
        Minimum inter-peak distance as a fraction of image width.

    Returns
    -------
    NDArray[np.intp]
        Sorted x-coordinates of lane centres.
    """
    width = len(projection)
    min_distance = max(int(width * min_distance_frac), 5)

    smoothed = smooth_projection(projection)

    # Iteratively lower the prominence threshold until we find enough peaks
    for prom_factor in np.linspace(0.5, 0.02, 20):
        prominence = prom_factor * (smoothed.max() - smoothed.min())
        peaks, _ = find_peaks(
            smoothed,
            distance=min_distance,
            prominence=prominence,
        )
        if len(peaks) >= n_lanes:
            break

    if len(peaks) < n_lanes:
        # Fall back: equidistant centres
        margin = width // (2 * n_lanes)
        peaks = np.linspace(margin, width - margin, n_lanes).astype(np.intp)
    elif len(peaks) > n_lanes:
        # Keep the *n_lanes* most prominent peaks
        prominences = smoothed[peaks]
        top_idx = np.argsort(prominences)[-n_lanes:]
        peaks = np.sort(peaks[top_idx])

    return peaks


def _assign_lane_types(n_lanes: int) -> List[LaneType]:
    """Return lane-type labels for the standard gel layout.

    Layout convention:
        Lane 0         → LADDER
        Lane 1 (odd)   → UNTREATED
        Lane 2 (even)  → TREATED
        ...
        Lane n-1       → LADDER

    Parameters
    ----------
    n_lanes : int
        Total number of lanes.

    Returns
    -------
    List[LaneType]
        One label per lane.
    """
    types: List[LaneType] = []
    for i in range(n_lanes):
        if i == 0 or i == n_lanes - 1:
            types.append(LaneType.LADDER)
        elif (i % 2) == 1:
            types.append(LaneType.UNTREATED)
        else:
            types.append(LaneType.TREATED)
    return types


def build_lane_boundaries(
    centers: NDArray[np.intp],
    image_width: int,
    width_frac: float = 0.6,
) -> List[Tuple[int, int]]:
    """Compute (x_start, x_end) for each lane from centres.

    The lane half-width is derived from the median inter-lane spacing
    scaled by *width_frac*.

    Parameters
    ----------
    centers : NDArray[np.intp]
        Sorted lane centre x-coordinates.
    image_width : int
        Total image width in pixels.
    width_frac : float
        Fraction of inter-lane spacing allocated to each lane.

    Returns
    -------
    List[Tuple[int, int]]
        (start, end) pairs.
    """
    if len(centers) < 2:
        half_w = image_width // 4
    else:
        spacings = np.diff(centers)
        half_w = int(np.median(spacings) * width_frac / 2)

    boundaries: List[Tuple[int, int]] = []
    for cx in centers:
        x0 = max(0, int(cx) - half_w)
        x1 = min(image_width, int(cx) + half_w)
        boundaries.append((x0, x1))
    return boundaries


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_lanes(
    image: NDArray[np.float64],
    n_lanes: int = 10,
    lane_types: Optional[List[LaneType]] = None,
    width_frac: float = 0.6,
) -> LaneDetectionResult:
    """Detect and classify lanes in a preprocessed gel image.

    Parameters
    ----------
    image : NDArray[np.float64]
        Preprocessed gel image (bright-band convention).
    n_lanes : int
        Expected number of lanes.
    lane_types : Optional[List[LaneType]]
        Override automatic lane-type assignment.
    width_frac : float
        Lane width as a fraction of median inter-lane spacing.

    Returns
    -------
    LaneDetectionResult
        Detected lanes with profiles and type labels.
    """
    projection = compute_vertical_projection(image)
    centers = detect_lane_centers(projection, n_lanes=n_lanes)
    boundaries = build_lane_boundaries(centers, image.shape[1], width_frac)

    if lane_types is None:
        lane_types = _assign_lane_types(len(centers))
    if len(lane_types) != len(centers):
        raise ValueError(
            f"lane_types length ({len(lane_types)}) != detected lanes ({len(centers)})"
        )

    lanes: List[Lane] = []
    for idx, ((x0, x1), cx, lt) in enumerate(
        zip(boundaries, centers, lane_types)
    ):
        profile = image[:, x0:x1].mean(axis=1)
        lanes.append(Lane(
            index=idx,
            x_start=x0,
            x_end=x1,
            x_center=int(cx),
            lane_type=lt,
            profile=profile,
        ))

    return LaneDetectionResult(lanes=lanes, vertical_projection=projection)
