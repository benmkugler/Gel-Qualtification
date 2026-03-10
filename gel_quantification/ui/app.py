"""
Interactive Tkinter-Based GUI for Gel Electrophoresis Quantification.

Provides a graphical interface for:
    - Loading gel electrophoresis images.
    - Adjusting preprocessing and detection parameters.
    - Manually refining lane boundaries.
    - Inspecting per-lane band/smear analysis.
    - Generating publication-quality figures and CSV exports.
"""

from __future__ import annotations

import csv
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

from ..core.band_detection import LaneAnalysis, analyse_lane
from ..core.image_io import GelImage, load_and_preprocess, preprocess, load_image
from ..core.lane_detection import (
    Lane, LaneDetectionResult, LaneType, detect_lanes,
)
from ..core.quantification import build_summary_table, normalise_to_total
from ..core.statistics import GroupStatistics, compare_treated_untreated
from ..visualization.plots import (
    apply_style,
    plot_annotated_gel,
    plot_band_smear_fractions,
    plot_composite_report,
    plot_degradation_index,
    plot_intensity_comparison,
    plot_lane_profiles,
    save_figure,
)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class GelAnalyzerApp:
    """Main Tkinter application for gel electrophoresis quantification."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Gel Electrophoresis Quantification Suite v1.0")
        self.root.geometry("1400x900")
        self.root.minsize(1000, 700)

        # State
        self._gel: Optional[GelImage] = None
        self._detection: Optional[LaneDetectionResult] = None
        self._analyses: Optional[List[LaneAnalysis]] = None
        self._group_stats: Optional[GroupStatistics] = None

        # Parameters (defaults)
        self._n_lanes = tk.IntVar(value=10)
        self._bg_block_size = tk.IntVar(value=128)
        self._denoise_kernel = tk.IntVar(value=3)
        self._lane_width_frac = tk.DoubleVar(value=0.6)
        self._band_prominence = tk.DoubleVar(value=0.05)
        self._smear_threshold = tk.DoubleVar(value=1.5)
        self._smear_min_len = tk.IntVar(value=10)

        self._build_ui()

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        # Menu bar
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open Image…", command=self._open_image,
                              accelerator="Cmd+O" if sys.platform == "darwin" else "Ctrl+O")
        file_menu.add_separator()
        file_menu.add_command(label="Export CSV…", command=self._export_csv)
        file_menu.add_command(label="Export Figures…", command=self._export_figures)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)

        # Main horizontal paned window
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Left panel — controls
        ctrl_frame = ttk.Frame(paned, width=320)
        paned.add(ctrl_frame, weight=0)
        self._build_controls(ctrl_frame)

        # Right panel — notebook (tabs)
        self._notebook = ttk.Notebook(paned)
        paned.add(self._notebook, weight=1)

        # Tab: Gel view
        self._tab_gel = ttk.Frame(self._notebook)
        self._notebook.add(self._tab_gel, text="Gel Image")

        # Tab: Profiles
        self._tab_profiles = ttk.Frame(self._notebook)
        self._notebook.add(self._tab_profiles, text="Lane Profiles")

        # Tab: Statistics
        self._tab_stats = ttk.Frame(self._notebook)
        self._notebook.add(self._tab_stats, text="Statistics")

        # Tab: Report
        self._tab_report = ttk.Frame(self._notebook)
        self._notebook.add(self._tab_report, text="Composite Report")

        # Tab: Data Table
        self._tab_table = ttk.Frame(self._notebook)
        self._notebook.add(self._tab_table, text="Data Table")

        # Status bar
        self._status_var = tk.StringVar(value="Ready.  Load an image to begin.")
        status = ttk.Label(self.root, textvariable=self._status_var, anchor="w",
                           relief="sunken")
        status.pack(fill=tk.X, side=tk.BOTTOM, padx=4, pady=2)

    def _build_controls(self, parent: ttk.Frame) -> None:
        """Build the left-hand parameter panel."""
        canvas = tk.Canvas(parent)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind("<Configure>",
                          lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        row = 0

        # --- File section ---
        ttk.Label(scroll_frame, text="FILE", font=("Helvetica", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=8, pady=(8, 2))
        row += 1
        ttk.Button(scroll_frame, text="Open Image…", command=self._open_image).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=8, pady=2)
        row += 1

        ttk.Separator(scroll_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        row += 1

        # --- Preprocessing ---
        ttk.Label(scroll_frame, text="PREPROCESSING",
                  font=("Helvetica", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=8, pady=(4, 2))
        row += 1

        row = self._add_slider(scroll_frame, row, "BG Block Size",
                                self._bg_block_size, 16, 512, 16)
        row = self._add_slider(scroll_frame, row, "Denoise Kernel",
                                self._denoise_kernel, 1, 11, 2)
        row += 1

        # --- Lane detection ---
        ttk.Label(scroll_frame, text="LANE DETECTION",
                  font=("Helvetica", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=8, pady=(4, 2))
        row += 1

        row = self._add_spinbox(scroll_frame, row, "Number of Lanes",
                                 self._n_lanes, 2, 20)
        row = self._add_slider_float(scroll_frame, row, "Lane Width Frac",
                                      self._lane_width_frac, 0.2, 0.95, 0.05)
        row += 1

        # --- Band / Smear detection ---
        ttk.Label(scroll_frame, text="BAND / SMEAR DETECTION",
                  font=("Helvetica", 10, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=8, pady=(4, 2))
        row += 1

        row = self._add_slider_float(scroll_frame, row, "Band Prominence",
                                      self._band_prominence, 0.01, 0.3, 0.01)
        row = self._add_slider_float(scroll_frame, row, "Smear Threshold",
                                      self._smear_threshold, 1.0, 5.0, 0.1)
        row = self._add_slider(scroll_frame, row, "Smear Min Length",
                                self._smear_min_len, 3, 60, 1)
        row += 1

        # --- Run ---
        ttk.Separator(scroll_frame, orient="horizontal").grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        row += 1
        ttk.Button(scroll_frame, text="▶  Run Full Analysis",
                   command=self._run_analysis).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=8, pady=4)
        row += 1
        ttk.Button(scroll_frame, text="⟳  Re-detect Lanes Only",
                   command=self._redetect_lanes).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=8, pady=2)

    # -----------------------------------------------------------------------
    # Widget helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _add_slider(parent, row, label, var, lo, hi, step):
        ttk.Label(parent, text=label, font=("Helvetica", 8)).grid(
            row=row, column=0, sticky="w", padx=8, pady=1)
        s = ttk.Scale(parent, from_=lo, to=hi, variable=var, orient="horizontal")
        s.grid(row=row, column=1, sticky="ew", padx=8, pady=1)
        return row + 1

    @staticmethod
    def _add_slider_float(parent, row, label, var, lo, hi, step):
        ttk.Label(parent, text=label, font=("Helvetica", 8)).grid(
            row=row, column=0, sticky="w", padx=8, pady=1)
        s = ttk.Scale(parent, from_=lo, to=hi, variable=var, orient="horizontal")
        s.grid(row=row, column=1, sticky="ew", padx=8, pady=1)
        return row + 1

    @staticmethod
    def _add_spinbox(parent, row, label, var, lo, hi):
        ttk.Label(parent, text=label, font=("Helvetica", 8)).grid(
            row=row, column=0, sticky="w", padx=8, pady=1)
        sb = ttk.Spinbox(parent, from_=lo, to=hi, textvariable=var, width=6)
        sb.grid(row=row, column=1, sticky="w", padx=8, pady=1)
        return row + 1

    # -----------------------------------------------------------------------
    # Canvas helpers
    # -----------------------------------------------------------------------

    def _embed_figure(self, parent: ttk.Frame, fig: plt.Figure) -> None:
        """Embed a matplotlib figure into a Tk frame, replacing previous content."""
        for child in parent.winfo_children():
            child.destroy()

        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, parent)
        toolbar.update()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # -----------------------------------------------------------------------
    # Actions
    # -----------------------------------------------------------------------

    def _open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Gel Electrophoresis Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            self._status_var.set(f"Loading {Path(path).name}…")
            self.root.update_idletasks()

            raw = load_image(path)
            processed = preprocess(
                raw,
                bg_block_size=self._bg_block_size.get(),
                denoise_kernel=self._ensure_odd(self._denoise_kernel.get()),
            )
            self._gel = GelImage(raw=raw, processed=processed, filepath=Path(path))
            self._status_var.set(
                f"Loaded: {Path(path).name}  ({raw.shape[1]}×{raw.shape[0]} px)"
            )
            self._run_analysis()
        except Exception as exc:
            messagebox.showerror("Load Error", str(exc))
            self._status_var.set("Error loading image.")

    def _ensure_odd(self, v: int) -> int:
        return v if v % 2 == 1 else v + 1

    def _redetect_lanes(self) -> None:
        if self._gel is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return
        self._status_var.set("Re-detecting lanes…")
        self.root.update_idletasks()
        try:
            self._detection = detect_lanes(
                self._gel.processed,
                n_lanes=self._n_lanes.get(),
                width_frac=self._lane_width_frac.get(),
            )
            self._show_gel_tab()
            self._status_var.set(
                f"Detected {len(self._detection.lanes)} lanes."
            )
        except Exception as exc:
            messagebox.showerror("Detection Error", str(exc))

    def _run_analysis(self) -> None:
        if self._gel is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        self._status_var.set("Running full analysis…")
        self.root.update_idletasks()

        try:
            # Re-preprocess with current params
            processed = preprocess(
                self._gel.raw,
                bg_block_size=self._bg_block_size.get(),
                denoise_kernel=self._ensure_odd(self._denoise_kernel.get()),
            )
            self._gel = GelImage(
                raw=self._gel.raw,
                processed=processed,
                filepath=self._gel.filepath,
            )

            # Lane detection
            self._detection = detect_lanes(
                processed,
                n_lanes=self._n_lanes.get(),
                width_frac=self._lane_width_frac.get(),
            )

            # Per-lane analysis
            self._analyses = []
            for lane in self._detection.lanes:
                la = analyse_lane(
                    lane.profile,
                    lane_index=lane.index,
                    band_prominence_frac=self._band_prominence.get(),
                    smear_threshold_factor=self._smear_threshold.get(),
                    smear_min_length=self._smear_min_len.get(),
                )
                self._analyses.append(la)

            # Statistics
            lane_types = [l.lane_type for l in self._detection.lanes]
            try:
                self._group_stats = compare_treated_untreated(
                    self._analyses, lane_types
                )
            except ValueError:
                self._group_stats = None

            # Update all tabs
            self._show_gel_tab()
            self._show_profiles_tab()
            self._show_stats_tab()
            self._show_report_tab()
            self._show_data_table()

            n_bands = sum(len(a.bands) for a in self._analyses)
            n_smears = sum(len(a.smears) for a in self._analyses)
            self._status_var.set(
                f"Analysis complete — {len(self._detection.lanes)} lanes, "
                f"{n_bands} bands, {n_smears} smears detected."
            )
        except Exception as exc:
            messagebox.showerror("Analysis Error", str(exc))
            self._status_var.set("Analysis failed.")
            raise

    # -----------------------------------------------------------------------
    # Tab renderers
    # -----------------------------------------------------------------------

    def _show_gel_tab(self) -> None:
        fig = plot_annotated_gel(
            self._gel.processed,
            self._detection.lanes,
            self._analyses,
        )
        self._embed_figure(self._tab_gel, fig)
        plt.close(fig)

    def _show_profiles_tab(self) -> None:
        fig = plot_lane_profiles(self._analyses, self._detection.lanes)
        self._embed_figure(self._tab_profiles, fig)
        plt.close(fig)

    def _show_stats_tab(self) -> None:
        if self._group_stats is None:
            for child in self._tab_stats.winfo_children():
                child.destroy()
            ttk.Label(self._tab_stats,
                      text="Insufficient paired data for statistics.").pack(
                pady=20)
            return
        # Two figures side by side via composite
        fig_intensity = plot_intensity_comparison(self._group_stats)
        fig_deg = plot_degradation_index(self._group_stats)

        # Combine into one figure
        combined, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        # Re-draw content into combined figure
        plt.close(combined)

        # Just show intensity comparison (primary)
        self._embed_figure(self._tab_stats, fig_intensity)
        plt.close(fig_intensity)
        plt.close(fig_deg)

    def _show_report_tab(self) -> None:
        if self._group_stats is None:
            for child in self._tab_report.winfo_children():
                child.destroy()
            # Show band/smear fractions only
            fig = plot_band_smear_fractions(
                self._analyses, self._detection.lanes
            )
            self._embed_figure(self._tab_report, fig)
            plt.close(fig)
            return
        fig = plot_composite_report(
            self._gel.processed,
            self._detection.lanes,
            self._analyses,
            self._group_stats,
        )
        self._embed_figure(self._tab_report, fig)
        plt.close(fig)

    def _show_data_table(self) -> None:
        for child in self._tab_table.winfo_children():
            child.destroy()

        columns = (
            "Lane", "Type", "Bands", "Smears",
            "Band Intensity", "Smear Intensity", "Total Intensity",
            "Band %", "Smear %",
        )
        tree = ttk.Treeview(self._tab_table, columns=columns, show="headings",
                            height=12)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100, anchor="center")
        tree.column("Lane", width=60)
        tree.column("Type", width=80)

        for la, lane in zip(self._analyses, self._detection.lanes):
            tree.insert("", "end", values=(
                f"L{lane.index + 1}",
                lane.lane_type.name.capitalize(),
                len(la.bands),
                len(la.smears),
                f"{la.total_band_intensity:.1f}",
                f"{la.total_smear_intensity:.1f}",
                f"{la.total_intensity:.1f}",
                f"{la.band_fraction * 100:.1f}%",
                f"{la.smear_fraction * 100:.1f}%",
            ))

        scroll = ttk.Scrollbar(self._tab_table, orient="vertical",
                               command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Statistics summary below
        if self._group_stats is not None:
            gs = self._group_stats
            summary_frame = ttk.LabelFrame(self._tab_table,
                                           text="Group Statistics Summary")
            summary_frame.pack(fill=tk.X, padx=8, pady=4)
            lines = [
                f"Pairs analysed: {gs.n_pairs}",
                f"Mean fold-change (treated/untreated): "
                f"{gs.mean_fold_change:.3f} ± {gs.std_fold_change:.3f}",
                f"95% CI fold-change: [{gs.ci_95_fold_change[0]:.3f}, "
                f"{gs.ci_95_fold_change[1]:.3f}]",
                f"Paired t-test (intensity): t = {gs.paired_t_stat_intensity:.3f}, "
                f"p = {gs.paired_p_value_intensity:.4f}",
                f"Cohen's d (intensity): {gs.cohens_d_intensity:.3f}",
                f"Mean degradation index: "
                f"{gs.mean_degradation_index:.4f} ± {gs.std_degradation_index:.4f}",
                f"Paired t-test (smear frac): t = {gs.paired_t_stat_smear:.3f}, "
                f"p = {gs.paired_p_value_smear:.4f}",
                f"Cohen's d (smear): {gs.cohens_d_smear:.3f}",
            ]
            ttk.Label(summary_frame, text="\n".join(lines),
                      font=("Courier", 8), justify="left").pack(padx=8, pady=4)

    # -----------------------------------------------------------------------
    # Export
    # -----------------------------------------------------------------------

    def _export_csv(self) -> None:
        if self._analyses is None:
            messagebox.showwarning("No Data", "Run analysis first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Quantification Data",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return

        rows = build_summary_table(
            self._analyses,
            labels=[f"Lane {l.index+1} ({l.lane_type.name})"
                    for l in self._detection.lanes],
        )
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Lane", "Label", "N_Bands", "N_Smears",
                "Band_Intensity", "Smear_Intensity", "Total_Intensity",
                "Band_Fraction", "Smear_Fraction", "Normalised_Intensity",
            ])
            for r in rows:
                writer.writerow([
                    r.lane_index + 1, r.lane_label, r.n_bands, r.n_smears,
                    f"{r.total_band_intensity:.2f}",
                    f"{r.total_smear_intensity:.2f}",
                    f"{r.total_intensity:.2f}",
                    f"{r.band_fraction:.4f}",
                    f"{r.smear_fraction:.4f}",
                    f"{r.normalised_intensity:.4f}",
                ])
        self._status_var.set(f"CSV exported → {path}")

    def _export_figures(self) -> None:
        if self._gel is None:
            messagebox.showwarning("No Data", "Run analysis first.")
            return
        dir_path = filedialog.askdirectory(title="Select Export Directory")
        if not dir_path:
            return
        out = Path(dir_path)

        try:
            fig1 = plot_annotated_gel(
                self._gel.processed, self._detection.lanes, self._analyses
            )
            save_figure(fig1, out / "annotated_gel.png")
            plt.close(fig1)

            fig2 = plot_lane_profiles(self._analyses, self._detection.lanes)
            save_figure(fig2, out / "lane_profiles.png")
            plt.close(fig2)

            fig3 = plot_band_smear_fractions(
                self._analyses, self._detection.lanes
            )
            save_figure(fig3, out / "band_smear_fractions.png")
            plt.close(fig3)

            if self._group_stats:
                fig4 = plot_intensity_comparison(self._group_stats)
                save_figure(fig4, out / "intensity_comparison.png")
                plt.close(fig4)

                fig5 = plot_degradation_index(self._group_stats)
                save_figure(fig5, out / "degradation_index.png")
                plt.close(fig5)

                fig6 = plot_composite_report(
                    self._gel.processed, self._detection.lanes,
                    self._analyses, self._group_stats,
                )
                save_figure(fig6, out / "composite_report.png")
                plt.close(fig6)

            self._status_var.set(f"Figures exported → {dir_path}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_app() -> None:
    """Launch the Gel Electrophoresis Quantification GUI."""
    root = tk.Tk()
    _app = GelAnalyzerApp(root)
    root.mainloop()
