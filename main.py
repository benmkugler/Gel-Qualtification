#!/usr/bin/env python3
"""
Gel Electrophoresis Quantification Suite — CLI Entry Point.

Usage
-----
    # Launch interactive GUI
    python main.py

    # Headless analysis with CSV + figure export
    python main.py --image path/to/gel.jpg --output results/ --headless

    # Specify lane count
    python main.py --image gel.jpg --output results/ --headless --lanes 10
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Must precede pyplot import for headless mode


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gel Electrophoresis Image Quantification Suite",
    )
    p.add_argument(
        "--image", "-i",
        type=str,
        default=None,
        help="Path to gel electrophoresis image (required for --headless).",
    )
    p.add_argument(
        "--output", "-o",
        type=str,
        default="./results",
        help="Output directory for figures and CSV (default: ./results).",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI). Requires --image.",
    )
    p.add_argument(
        "--lanes", "-n",
        type=int,
        default=10,
        help="Expected number of lanes (default: 10).",
    )
    p.add_argument(
        "--bg-block-size",
        type=int,
        default=128,
        help="Background estimation block size (default: 128).",
    )
    p.add_argument(
        "--denoise-kernel",
        type=int,
        default=3,
        help="Median filter kernel size (default: 3).",
    )
    p.add_argument(
        "--band-prominence",
        type=float,
        default=0.05,
        help="Minimum band prominence fraction (default: 0.05).",
    )
    p.add_argument(
        "--smear-threshold",
        type=float,
        default=1.5,
        help="Smear detection threshold factor (default: 1.5).",
    )
    return p.parse_args()


def _headless_analysis(args: argparse.Namespace) -> None:
    """Run the full analysis pipeline without GUI."""
    import matplotlib.pyplot as plt

    from gel_quantification.core.band_detection import analyse_lane
    from gel_quantification.core.image_io import load_and_preprocess
    from gel_quantification.core.lane_detection import detect_lanes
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

    if not args.image:
        print("ERROR: --image is required in headless mode.", file=sys.stderr)
        sys.exit(1)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading image: {args.image}")
    gel = load_and_preprocess(
        args.image,
        bg_block_size=args.bg_block_size,
        denoise_kernel=args.denoise_kernel,
    )
    print(f"  Image dimensions: {gel.width} × {gel.height} px")

    print(f"Detecting {args.lanes} lanes…")
    detection = detect_lanes(gel.processed, n_lanes=args.lanes)
    print(f"  Detected {len(detection.lanes)} lanes.")

    print("Analysing bands and smears…")
    analyses = [
        analyse_lane(
            lane.profile,
            lane_index=lane.index,
            band_prominence_frac=args.band_prominence,
            smear_threshold_factor=args.smear_threshold,
        )
        for lane in detection.lanes
    ]
    n_bands = sum(len(a.bands) for a in analyses)
    n_smears = sum(len(a.smears) for a in analyses)
    print(f"  {n_bands} bands, {n_smears} smears detected.")

    # Statistics
    lane_types = [l.lane_type for l in detection.lanes]
    try:
        group_stats = compare_treated_untreated(analyses, lane_types)
        print(f"  {group_stats.n_pairs} paired comparisons.")
        print(f"  Mean fold-change: {group_stats.mean_fold_change:.3f} "
              f"± {group_stats.std_fold_change:.3f}")
        print(f"  Paired t-test (intensity): p = "
              f"{group_stats.paired_p_value_intensity:.4f}")
        print(f"  Mean degradation index: "
              f"{group_stats.mean_degradation_index:.4f}")
    except ValueError as exc:
        print(f"  Warning: {exc}")
        group_stats = None

    # CSV export
    csv_path = out / "quantification.csv"
    labels = [
        f"Lane {l.index + 1} ({l.lane_type.name})"
        for l in detection.lanes
    ]
    summary = build_summary_table(analyses, labels=labels)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Lane", "Label", "N_Bands", "N_Smears",
            "Band_Intensity", "Smear_Intensity", "Total_Intensity",
            "Band_Fraction", "Smear_Fraction", "Normalised_Intensity",
        ])
        for r in summary:
            writer.writerow([
                r.lane_index + 1, r.lane_label, r.n_bands, r.n_smears,
                f"{r.total_band_intensity:.2f}",
                f"{r.total_smear_intensity:.2f}",
                f"{r.total_intensity:.2f}",
                f"{r.band_fraction:.4f}",
                f"{r.smear_fraction:.4f}",
                f"{r.normalised_intensity:.4f}",
            ])
    print(f"  CSV → {csv_path}")

    # Figures
    print("Generating figures…")

    fig1 = plot_annotated_gel(gel.processed, detection.lanes, analyses)
    save_figure(fig1, out / "annotated_gel.png")
    plt.close(fig1)

    fig2 = plot_lane_profiles(analyses, detection.lanes)
    save_figure(fig2, out / "lane_profiles.png")
    plt.close(fig2)

    fig3 = plot_band_smear_fractions(analyses, detection.lanes)
    save_figure(fig3, out / "band_smear_fractions.png")
    plt.close(fig3)

    if group_stats is not None:
        fig4 = plot_intensity_comparison(group_stats)
        save_figure(fig4, out / "intensity_comparison.png")
        plt.close(fig4)

        fig5 = plot_degradation_index(group_stats)
        save_figure(fig5, out / "degradation_index.png")
        plt.close(fig5)

        fig6 = plot_composite_report(
            gel.processed, detection.lanes, analyses, group_stats,
        )
        save_figure(fig6, out / "composite_report.png")
        plt.close(fig6)

    print(f"Done. All outputs in: {out.resolve()}")


def main() -> None:
    args = _parse_args()

    if args.headless:
        _headless_analysis(args)
    else:
        # GUI mode
        matplotlib.use("TkAgg")
        from gel_quantification.ui.app import run_app
        run_app()


if __name__ == "__main__":
    main()
