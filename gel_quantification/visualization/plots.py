"""
Publication-Quality Visualisation for Gel Electrophoresis Analysis.

Generates:
    1. Annotated gel overlays (lane boundaries, band/smear regions).
    2. Lane intensity profile plots (1-D densitograms).
    3. Comparative bar charts (treated vs. untreated).
    4. Degradation-index summary plots.
    5. Multi-panel composite figures suitable for journal supplementary data.

All figures conform to common journal formatting requirements:
    - 300 DPI minimum.
    - Sans-serif font (Helvetica / Arial).
    - Colour-blind-safe palettes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
from numpy.typing import NDArray

from ..core.band_detection import BandFeature, LaneAnalysis, SmearFeature
from ..core.lane_detection import Lane, LaneDetectionResult, LaneType
from ..core.statistics import GroupStatistics, PairedComparison

# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

_STYLE: Dict = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.transparent": False,
}

# Colour-blind-safe palette (Okabe–Ito)
COLOUR_BAND = "#0072B2"      # Blue
COLOUR_SMEAR = "#D55E00"     # Vermillion
COLOUR_UNTREATED = "#009E73"  # Bluish green
COLOUR_TREATED = "#CC79A7"   # Reddish purple
COLOUR_LADDER = "#999999"
COLOUR_BG = "#F0F0F0"


def apply_style() -> None:
    """Apply publication-quality matplotlib rcParams."""
    matplotlib.rcParams.update(_STYLE)


# ---------------------------------------------------------------------------
# 1. Annotated gel overlay
# ---------------------------------------------------------------------------

def plot_annotated_gel(
    image: NDArray[np.float64],
    lanes: List[Lane],
    analyses: Optional[List[LaneAnalysis]] = None,
    title: str = "Gel Electrophoresis — Lane Annotation",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Overlay lane boundaries, band and smear regions on the gel image.

    Parameters
    ----------
    image : NDArray[np.float64]
        Preprocessed gel image.
    lanes : List[Lane]
        Detected lanes.
    analyses : Optional[List[LaneAnalysis]]
        If provided, band and smear regions are highlighted.
    title : str
        Figure title.
    ax : Optional[plt.Axes]
        Pre-existing axes; if *None* a new figure is created.

    Returns
    -------
    plt.Figure
    """
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    # Display in inverted grayscale (white background, dark bands) for readability
    ax.imshow(1.0 - image, cmap="gray", aspect="auto")

    for lane in lanes:
        colour = {
            LaneType.LADDER: COLOUR_LADDER,
            LaneType.UNTREATED: COLOUR_UNTREATED,
            LaneType.TREATED: COLOUR_TREATED,
        }.get(lane.lane_type, "#333333")

        # Lane boundary rectangle
        rect = mpatches.Rectangle(
            (lane.x_start, 0), lane.x_end - lane.x_start, image.shape[0],
            linewidth=0.8, edgecolor=colour, facecolor="none",
            linestyle="--", alpha=0.8,
        )
        ax.add_patch(rect)

        # Label
        ax.text(
            lane.x_center, -8, f"L{lane.index + 1}",
            ha="center", va="bottom", fontsize=6, fontweight="bold",
            color=colour,
        )

    if analyses is not None:
        for la in analyses:
            lane = lanes[la.lane_index]
            for band in la.bands:
                rect = mpatches.Rectangle(
                    (lane.x_start, band.row_start),
                    lane.x_end - lane.x_start,
                    band.row_end - band.row_start,
                    linewidth=0.6, edgecolor=COLOUR_BAND,
                    facecolor=COLOUR_BAND, alpha=0.18,
                )
                ax.add_patch(rect)
            for smear in la.smears:
                rect = mpatches.Rectangle(
                    (lane.x_start, smear.row_start),
                    lane.x_end - lane.x_start,
                    smear.row_end - smear.row_start,
                    linewidth=0.6, edgecolor=COLOUR_SMEAR,
                    facecolor=COLOUR_SMEAR, alpha=0.18,
                )
                ax.add_patch(rect)

    # Legend
    handles = [
        mpatches.Patch(facecolor=COLOUR_BAND, alpha=0.4, label="Band"),
        mpatches.Patch(facecolor=COLOUR_SMEAR, alpha=0.4, label="Smear"),
        mpatches.Patch(edgecolor=COLOUR_UNTREATED, facecolor="none",
                       linestyle="--", label="Untreated"),
        mpatches.Patch(edgecolor=COLOUR_TREATED, facecolor="none",
                       linestyle="--", label="Treated"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6, framealpha=0.9)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Pixel position (horizontal)")
    ax.set_ylabel("Migration distance (px)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Lane intensity profiles (densitograms)
# ---------------------------------------------------------------------------

def plot_lane_profiles(
    analyses: List[LaneAnalysis],
    lanes: List[Lane],
    title: str = "Lane Intensity Profiles (Densitograms)",
    ncols: int = 5,
) -> plt.Figure:
    """Plot 1-D intensity profiles for each lane with band/smear annotations.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
        Per-lane analyses.
    lanes : List[Lane]
        Lane metadata (for labels).
    title : str
        Super-title.
    ncols : int
        Number of subplot columns.

    Returns
    -------
    plt.Figure
    """
    apply_style()
    n = len(analyses)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.5),
                             sharex=False, sharey=True)
    axes_flat = np.array(axes).flatten()

    for idx, (la, lane) in enumerate(zip(analyses, lanes)):
        ax = axes_flat[idx]
        rows = np.arange(len(la.profile))
        ax.plot(la.profile, rows, color="#333333", linewidth=0.6)
        ax.fill_betweenx(rows, 0, la.profile, alpha=0.08, color="#333333")

        # Shade bands
        for band in la.bands:
            ax.axhspan(band.row_start, band.row_end,
                       color=COLOUR_BAND, alpha=0.2)

        # Shade smears
        for smear in la.smears:
            ax.axhspan(smear.row_start, smear.row_end,
                       color=COLOUR_SMEAR, alpha=0.2)

        # Background line
        ax.axvline(la.background_level, color="red", linewidth=0.4,
                    linestyle=":", alpha=0.6)

        ax.invert_yaxis()
        type_label = lane.lane_type.name.capitalize()
        ax.set_title(f"L{lane.index + 1} ({type_label})", fontsize=7)
        ax.tick_params(labelsize=5)

    # Hide empty subplots
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ---------------------------------------------------------------------------
# 3. Comparative bar chart
# ---------------------------------------------------------------------------

def plot_intensity_comparison(
    group_stats: GroupStatistics,
    title: str = "Treated vs. Untreated — Total Integrated Intensity",
) -> plt.Figure:
    """Paired bar chart of total intensity for each untreated ↔ treated pair.

    Parameters
    ----------
    group_stats : GroupStatistics
        Statistical comparison output.
    title : str
        Figure title.

    Returns
    -------
    plt.Figure
    """
    apply_style()
    pairs = group_stats.pairs
    n = len(pairs)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(4, n * 1.2), 3.5))
    ut_vals = [p.untreated_total for p in pairs]
    tr_vals = [p.treated_total for p in pairs]

    bars_ut = ax.bar(x - width / 2, ut_vals, width, label="Untreated",
                     color=COLOUR_UNTREATED, edgecolor="black", linewidth=0.4)
    bars_tr = ax.bar(x + width / 2, tr_vals, width, label="Treated",
                     color=COLOUR_TREATED, edgecolor="black", linewidth=0.4)

    ax.set_xlabel("Sample Pair")
    ax.set_ylabel("Total Integrated Intensity (a.u.)")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pair {p.pair_index + 1}" for p in pairs], fontsize=7)
    ax.legend(fontsize=7)

    # Annotate p-value
    pval = group_stats.paired_p_value_intensity
    sig_str = _significance_label(pval)
    ax.text(0.98, 0.95, f"Paired t-test: p = {pval:.4f} {sig_str}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6,
            fontstyle="italic")

    fig.tight_layout()
    return fig


def _significance_label(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# ---------------------------------------------------------------------------
# 4. Degradation index plot
# ---------------------------------------------------------------------------

def plot_degradation_index(
    group_stats: GroupStatistics,
    title: str = "Degradation Index (Smear Fraction Δ)",
) -> plt.Figure:
    """Plot degradation indices across pairs with CI.

    Parameters
    ----------
    group_stats : GroupStatistics
    title : str

    Returns
    -------
    plt.Figure
    """
    apply_style()
    pairs = group_stats.pairs
    n = len(pairs)
    x = np.arange(n)
    deg_vals = [p.degradation_index for p in pairs]

    fig, ax = plt.subplots(figsize=(max(4, n * 1.2), 3))
    ax.bar(x, deg_vals, color=COLOUR_SMEAR, edgecolor="black", linewidth=0.4,
           alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(group_stats.mean_degradation_index, color="red",
               linewidth=0.8, linestyle="--", label="Mean")

    # CI band
    ci_lo, ci_hi = group_stats.ci_95_degradation
    ax.axhspan(ci_lo, ci_hi, color="red", alpha=0.08, label="95 % CI")

    ax.set_xlabel("Sample Pair")
    ax.set_ylabel("Δ Smear Fraction (treated − untreated)")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pair {p.pair_index + 1}" for p in pairs], fontsize=7)
    ax.legend(fontsize=6, loc="best")

    pval = group_stats.paired_p_value_smear
    sig = _significance_label(pval)
    ax.text(0.98, 0.95, f"p = {pval:.4f} {sig}  |  d = {group_stats.cohens_d_smear:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6,
            fontstyle="italic")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Band vs. Smear fraction stacked bar
# ---------------------------------------------------------------------------

def plot_band_smear_fractions(
    analyses: List[LaneAnalysis],
    lanes: List[Lane],
    title: str = "Band vs. Smear Fraction per Lane",
) -> plt.Figure:
    """Stacked bar chart of band and smear fraction for every lane.

    Parameters
    ----------
    analyses : List[LaneAnalysis]
    lanes : List[Lane]
    title : str

    Returns
    -------
    plt.Figure
    """
    apply_style()
    n = len(analyses)
    x = np.arange(n)
    band_fracs = [a.band_fraction for a in analyses]
    smear_fracs = [a.smear_fraction for a in analyses]

    fig, ax = plt.subplots(figsize=(max(5, n * 0.8), 3.5))
    ax.bar(x, band_fracs, label="Bands", color=COLOUR_BAND,
           edgecolor="black", linewidth=0.3)
    ax.bar(x, smear_fracs, bottom=band_fracs, label="Smears",
           color=COLOUR_SMEAR, edgecolor="black", linewidth=0.3)

    labels = []
    for lane in lanes:
        lt = lane.lane_type.name[0]  # L / U / T
        labels.append(f"L{lane.index + 1} ({lt})")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("Fraction of Total Intensity")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Composite multi-panel figure
# ---------------------------------------------------------------------------

def plot_composite_report(
    image: NDArray[np.float64],
    lanes: List[Lane],
    analyses: List[LaneAnalysis],
    group_stats: GroupStatistics,
    title: str = "Gel Electrophoresis Quantification Report",
) -> plt.Figure:
    """Generate a multi-panel composite figure for the full analysis.

    Panels
    ------
    A — Annotated gel image.
    B — Intensity comparison (bar chart).
    C — Band/smear fractions.
    D — Degradation index.

    Parameters
    ----------
    image, lanes, analyses, group_stats
        Standard analysis outputs.
    title : str
        Super-title.

    Returns
    -------
    plt.Figure
    """
    apply_style()
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # Panel A — gel overlay
    ax_a = fig.add_subplot(gs[0, 0])
    plot_annotated_gel(image, lanes, analyses, title="(A) Annotated Gel", ax=ax_a)

    # Panel B — intensity comparison
    ax_b = fig.add_subplot(gs[0, 1])
    pairs = group_stats.pairs
    n = len(pairs)
    x = np.arange(n)
    width = 0.35
    ax_b.bar(x - width / 2, [p.untreated_total for p in pairs], width,
             label="Untreated", color=COLOUR_UNTREATED, edgecolor="black", linewidth=0.4)
    ax_b.bar(x + width / 2, [p.treated_total for p in pairs], width,
             label="Treated", color=COLOUR_TREATED, edgecolor="black", linewidth=0.4)
    ax_b.set_title("(B) Total Intensity Comparison", fontsize=9, fontweight="bold")
    ax_b.set_xlabel("Sample Pair")
    ax_b.set_ylabel("Integrated Intensity (a.u.)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"Pair {i+1}" for i in range(n)], fontsize=7)
    ax_b.legend(fontsize=6)
    pval = group_stats.paired_p_value_intensity
    ax_b.text(0.98, 0.95, f"p = {pval:.4f} {_significance_label(pval)}",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=6,
              fontstyle="italic")

    # Panel C — band/smear fractions
    ax_c = fig.add_subplot(gs[1, 0])
    band_fracs = [a.band_fraction for a in analyses]
    smear_fracs = [a.smear_fraction for a in analyses]
    xc = np.arange(len(analyses))
    ax_c.bar(xc, band_fracs, label="Bands", color=COLOUR_BAND,
             edgecolor="black", linewidth=0.3)
    ax_c.bar(xc, smear_fracs, bottom=band_fracs, label="Smears",
             color=COLOUR_SMEAR, edgecolor="black", linewidth=0.3)
    ax_c.set_title("(C) Band / Smear Fractions", fontsize=9, fontweight="bold")
    ax_c.set_ylabel("Fraction")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"L{l.index+1}" for l in lanes], fontsize=6, rotation=45)
    ax_c.legend(fontsize=6)

    # Panel D — degradation index
    ax_d = fig.add_subplot(gs[1, 1])
    deg = [p.degradation_index for p in pairs]
    ax_d.bar(np.arange(n), deg, color=COLOUR_SMEAR, edgecolor="black", linewidth=0.4)
    ax_d.axhline(0, color="black", linewidth=0.5)
    ax_d.axhline(group_stats.mean_degradation_index, color="red",
                 linewidth=0.8, linestyle="--")
    ax_d.set_title("(D) Degradation Index", fontsize=9, fontweight="bold")
    ax_d.set_xlabel("Sample Pair")
    ax_d.set_ylabel("Δ Smear Fraction")
    ax_d.set_xticks(np.arange(n))
    ax_d.set_xticklabels([f"Pair {i+1}" for i in range(n)], fontsize=7)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    return fig


# ---------------------------------------------------------------------------
# Convenience: save figure
# ---------------------------------------------------------------------------

def save_figure(
    fig: plt.Figure,
    path: str | Path,
    dpi: int = 300,
    fmt: str = "png",
) -> Path:
    """Save a figure to disk.

    Parameters
    ----------
    fig : plt.Figure
    path : str | Path
    dpi : int
    fmt : str

    Returns
    -------
    Path
        Resolved output path.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, format=fmt, bbox_inches="tight")
    return p
