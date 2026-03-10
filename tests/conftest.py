"""
Test Fixtures and Synthetic Gel Image Generation.

Produces deterministic, parametric synthetic gel images with known ground-truth
lane positions, band locations, and smear regions for rigorous validation of
every analysis pipeline stage.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Synthetic gel generator
# ---------------------------------------------------------------------------

def make_gaussian_band(
    height: int,
    center: int,
    sigma: float,
    amplitude: float,
) -> NDArray[np.float64]:
    """1-D Gaussian peak centred at *center* within a vector of length *height*."""
    x = np.arange(height, dtype=np.float64)
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def make_smear(
    height: int,
    start: int,
    length: int,
    amplitude: float,
    decay_rate: float = 0.03,
) -> NDArray[np.float64]:
    """Exponentially decaying smear starting at *start*."""
    profile = np.zeros(height, dtype=np.float64)
    for i in range(length):
        row = start + i
        if 0 <= row < height:
            profile[row] = amplitude * np.exp(-decay_rate * i)
    return profile


def synthesise_lane_profile(
    height: int = 400,
    bands: List[Tuple[int, float, float]] | None = None,
    smear_params: Tuple[int, int, float, float] | None = None,
    noise_std: float = 0.01,
    background: float = 0.05,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate a synthetic lane intensity profile.

    Parameters
    ----------
    height : int
        Profile length (pixels).
    bands : list of (center, sigma, amplitude)
        Gaussian band specifications.
    smear_params : (start, length, amplitude, decay_rate)
        Smear specification.
    noise_std : float
        Additive Gaussian noise σ.
    background : float
        Constant background level.
    seed : int
        RNG seed.

    Returns
    -------
    NDArray[np.float64]
        Synthetic profile in [0, ~1].
    """
    rng = np.random.RandomState(seed)
    profile = np.full(height, background, dtype=np.float64)

    if bands is None:
        bands = [(100, 8.0, 0.8), (200, 6.0, 0.5)]

    for center, sigma, amp in bands:
        profile += make_gaussian_band(height, center, sigma, amp)

    if smear_params is not None:
        start, length, amp, decay = smear_params
        profile += make_smear(height, start, length, amp, decay)

    profile += rng.normal(0, noise_std, height)
    profile = np.clip(profile, 0, None)
    return profile


def synthesise_gel_image(
    height: int = 400,
    width: int = 600,
    n_lanes: int = 10,
    lane_band_specs: List[List[Tuple[int, float, float]]] | None = None,
    lane_smear_specs: List[Tuple[int, int, float, float] | None] | None = None,
    background: float = 0.05,
    noise_std: float = 0.01,
    lane_sigma: float = 15.0,
    seed: int = 42,
) -> Tuple[NDArray[np.float64], List[int]]:
    """Generate a full synthetic gel image with known lane centres.

    Parameters
    ----------
    height, width : int
        Image dimensions.
    n_lanes : int
        Number of lanes.
    lane_band_specs : list of band specifications per lane.
    lane_smear_specs : list of smear specifications per lane.
    background : float
        Global background level.
    noise_std : float
        Image noise.
    lane_sigma : float
        Horizontal Gaussian spread of each lane.
    seed : int
        RNG seed.

    Returns
    -------
    image : NDArray[np.float64]
        Synthetic gel image.
    centers : List[int]
        Ground-truth lane centre x-coordinates.
    """
    rng = np.random.RandomState(seed)
    image = np.full((height, width), background, dtype=np.float64)

    margin = width // (2 * n_lanes)
    centers = np.linspace(margin, width - margin, n_lanes).astype(int).tolist()

    if lane_band_specs is None:
        # Default: all lanes get the same two bands
        lane_band_specs = [
            [(100, 8.0, 0.8), (200, 6.0, 0.5)] for _ in range(n_lanes)
        ]

    if lane_smear_specs is None:
        # Alternate lanes: untreated (no smear) vs treated (smear below band 1)
        lane_smear_specs = []
        for i in range(n_lanes):
            if i == 0 or i == n_lanes - 1:
                lane_smear_specs.append(None)  # ladder
            elif i % 2 == 0:
                # treated — add smear
                lane_smear_specs.append((210, 100, 0.3, 0.02))
            else:
                lane_smear_specs.append(None)  # untreated

    x_coords = np.arange(width, dtype=np.float64)

    for lane_idx, cx in enumerate(centers):
        # Horizontal Gaussian envelope
        h_envelope = np.exp(-0.5 * ((x_coords - cx) / lane_sigma) ** 2)

        bands = lane_band_specs[lane_idx] if lane_idx < len(lane_band_specs) else []
        smear = lane_smear_specs[lane_idx] if lane_idx < len(lane_smear_specs) else None

        profile = synthesise_lane_profile(
            height=height,
            bands=bands,
            smear_params=smear,
            noise_std=0,  # add noise globally later
            background=0,
            seed=seed + lane_idx,
        )

        image += np.outer(profile, h_envelope)

    image += rng.normal(0, noise_std, image.shape)
    image = np.clip(image, 0, 1)
    return image, centers


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_profile_clean() -> NDArray[np.float64]:
    """Clean synthetic lane profile with two bands, no smear."""
    return synthesise_lane_profile(
        height=400,
        bands=[(100, 8.0, 0.8), (250, 6.0, 0.5)],
        smear_params=None,
        noise_std=0.005,
    )


@pytest.fixture
def synthetic_profile_with_smear() -> NDArray[np.float64]:
    """Synthetic lane profile with one band and a prominent smear."""
    return synthesise_lane_profile(
        height=400,
        bands=[(100, 8.0, 0.8)],
        smear_params=(115, 120, 0.35, 0.025),
        noise_std=0.005,
    )


@pytest.fixture
def synthetic_gel_10lane() -> Tuple[NDArray[np.float64], List[int]]:
    """10-lane synthetic gel image with known centres."""
    return synthesise_gel_image(
        height=400, width=600, n_lanes=10, seed=42,
    )


@pytest.fixture
def synthetic_gel_image_only(synthetic_gel_10lane):
    """Just the image from the 10-lane gel."""
    return synthetic_gel_10lane[0]


@pytest.fixture
def synthetic_gel_centers(synthetic_gel_10lane):
    """Just the ground-truth centres from the 10-lane gel."""
    return synthetic_gel_10lane[1]
