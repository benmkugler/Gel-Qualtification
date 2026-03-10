"""
Image I/O and Preprocessing for Gel Electrophoresis Images.

Handles loading, validation, grayscale conversion, background correction,
and intensity inversion so that downstream analysis always operates on a
canonical representation: **dark background, bright bands** (optical-density
convention).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import median_filter, uniform_filter


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GelImage:
    """Immutable container for a preprocessed gel image.

    Attributes
    ----------
    raw : NDArray[np.float64]
        Original grayscale image normalised to [0, 1].
    processed : NDArray[np.float64]
        Background-corrected, denoised image in OD convention (bright = DNA).
    filepath : Optional[Path]
        Source file path, if loaded from disk.
    """
    raw: NDArray[np.float64]
    processed: NDArray[np.float64]
    filepath: Optional[Path] = field(default=None)

    @property
    def height(self) -> int:
        return self.processed.shape[0]

    @property
    def width(self) -> int:
        return self.processed.shape[1]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_image(path: str | Path) -> NDArray[np.float64]:
    """Load an image from *path* and return a float64 grayscale array in [0, 1].

    Parameters
    ----------
    path : str | Path
        Filesystem path to an image file.

    Returns
    -------
    NDArray[np.float64]
        2-D array with values in [0.0, 1.0].

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the file extension is unsupported or the image cannot be decoded.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported extension '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    try:
        img = Image.open(path).convert("L")
    except Exception as exc:
        raise ValueError(f"Cannot decode image at {path}: {exc}") from exc

    arr = np.asarray(img, dtype=np.float64) / 255.0
    return arr


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------

def estimate_background(
    image: NDArray[np.float64],
    block_size: int = 128,
) -> NDArray[np.float64]:
    """Estimate a smooth background surface via large-kernel uniform filtering.

    Uses a rolling-mean approximation to model the slowly varying background
    illumination artefact common in trans-UV or white-light gel documentation
    systems.

    Parameters
    ----------
    image : NDArray[np.float64]
        Input grayscale image.
    block_size : int
        Kernel half-width for the rolling mean.

    Returns
    -------
    NDArray[np.float64]
        Estimated background surface, same shape as *image*.
    """
    return uniform_filter(image, size=block_size)


def correct_background(
    image: NDArray[np.float64],
    block_size: int = 128,
) -> NDArray[np.float64]:
    """Subtract estimated background and re-normalise to [0, 1].

    Parameters
    ----------
    image : NDArray[np.float64]
        Grayscale image in [0, 1].
    block_size : int
        Background estimation kernel half-width.

    Returns
    -------
    NDArray[np.float64]
        Background-corrected image clipped to [0, 1].
    """
    bg = estimate_background(image, block_size)
    corrected = image - bg
    # Shift minimum to zero, then normalise
    corrected -= corrected.min()
    max_val = corrected.max()
    if max_val > 0:
        corrected /= max_val
    return corrected


def denoise(
    image: NDArray[np.float64],
    kernel_size: int = 3,
) -> NDArray[np.float64]:
    """Apply median filtering to suppress salt-and-pepper / CCD noise.

    Parameters
    ----------
    image : NDArray[np.float64]
        Input image.
    kernel_size : int
        Side length of the square median kernel (must be odd).

    Returns
    -------
    NDArray[np.float64]
        Denoised image.
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    return median_filter(image, size=kernel_size)


def ensure_bright_bands(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """Invert image if necessary so that DNA signal is *bright* (high pixel value).

    Heuristic: if the mean intensity of the image exceeds 0.5, the background
    is bright and bands are dark (standard gel photograph convention); invert
    in that case.

    Parameters
    ----------
    image : NDArray[np.float64]
        Grayscale image in [0, 1].

    Returns
    -------
    NDArray[np.float64]
        Image in OD convention (bright = DNA).
    """
    if image.mean() > 0.5:
        return 1.0 - image
    return image.copy()


def preprocess(
    image: NDArray[np.float64],
    bg_block_size: int = 128,
    denoise_kernel: int = 3,
    invert: bool = True,
) -> NDArray[np.float64]:
    """Full preprocessing pipeline.

    Steps
    -----
    1. (Optional) Invert so bands are bright.
    2. Denoise via median filter.
    3. Background correction.

    Parameters
    ----------
    image : NDArray[np.float64]
        Raw grayscale image in [0, 1].
    bg_block_size : int
        Background-estimation kernel half-width.
    denoise_kernel : int
        Median-filter kernel size.
    invert : bool
        Whether to auto-invert for bright-band convention.

    Returns
    -------
    NDArray[np.float64]
        Preprocessed image in [0, 1].
    """
    out = image.copy()
    if invert:
        out = ensure_bright_bands(out)
    out = denoise(out, denoise_kernel)
    out = correct_background(out, bg_block_size)
    return out


# ---------------------------------------------------------------------------
# Convenience constructor
# ---------------------------------------------------------------------------

def load_and_preprocess(
    path: str | Path,
    bg_block_size: int = 128,
    denoise_kernel: int = 3,
) -> GelImage:
    """Load an image from disk and run the full preprocessing pipeline.

    Parameters
    ----------
    path : str | Path
        Image file path.
    bg_block_size : int
        Background-estimation kernel half-width.
    denoise_kernel : int
        Median filter kernel size.

    Returns
    -------
    GelImage
        Preprocessed gel image container.
    """
    raw = load_image(path)
    processed = preprocess(raw, bg_block_size, denoise_kernel)
    return GelImage(raw=raw, processed=processed, filepath=Path(path))
