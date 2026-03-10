# Gel Electrophoresis Quantification Suite

Publication-grade densitometric analysis of gel electrophoresis images. Detects lanes, discriminates intact DNA bands from degradation smears, and performs paired statistical comparison of treated versus untreated samples.

## Features

- **Automatic lane detection** — peak-finding on vertical intensity projection with adaptive fallback.
- **Band quantification** — Gaussian peak detection with FWHM, integrated intensity, and positional metrics.
- **Smear detection** — identifies degradation regions downstream of bands via intensity-decay analysis.
- **Statistical comparison** — paired *t*-tests, Wilcoxon signed-rank, Cohen's *d*, and 95 % confidence intervals.
- **Publication-quality figures** — annotated gel overlays, densitograms, stacked bar charts, composite multi-panel reports.
- **Interactive GUI** — Tkinter-based interface with parameter sliders, tabbed views, and CSV/figure export.
- **Headless CLI** — batch processing for automated pipelines.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Interactive GUI

```bash
python main.py
```

### Headless CLI

```bash
python main.py --headless --image path/to/gel.jpg --output results/ --lanes 10
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--image`, `-i` | — | Input gel image path |
| `--output`, `-o` | `./results` | Output directory |
| `--headless` | `false` | Disable GUI |
| `--lanes`, `-n` | `10` | Expected lane count |
| `--bg-block-size` | `128` | Background estimation kernel |
| `--denoise-kernel` | `3` | Median filter kernel size |
| `--band-prominence` | `0.05` | Min band prominence fraction |
| `--smear-threshold` | `1.5` | Smear detection threshold |

## Gel Layout Convention

```
Lane 1   — Molecular-weight ladder
Lane 2   — Untreated (sample 1)
Lane 3   — Treated   (sample 1)
Lane 4   — Untreated (sample 2)
Lane 5   — Treated   (sample 2)
...
Lane 10  — Molecular-weight ladder
```

## Architecture

```
gel_quantification/
├── core/
│   ├── image_io.py          # Loading, preprocessing, background correction
│   ├── lane_detection.py    # Vertical-projection lane segmentation
│   ├── band_detection.py    # Band & smear detection, per-lane analysis
│   ├── quantification.py    # Normalisation, summary tables
│   └── statistics.py        # Paired hypothesis testing, effect sizes
├── visualization/
│   └── plots.py             # All publication-quality figure generators
├── ui/
│   └── app.py               # Tkinter interactive GUI
tests/
├── conftest.py              # Synthetic gel generator, fixtures
├── test_image_io.py         # 16 tests
├── test_lane_detection.py   # 14 tests
├── test_band_detection.py   # 20 tests
├── test_quantification.py   # 9 tests
├── test_statistics.py       # 12 tests
└── test_integration.py      # 14 tests — full pipeline + figure smoke tests
main.py                      # CLI / GUI entry point
```

## Running Tests

```bash
python -m pytest tests/ -v
python -m pytest tests/ -v --cov=gel_quantification --cov-report=term-missing
```

## Outputs

- `quantification.csv` — per-lane band/smear intensity, fractions, normalised values.
- `annotated_gel.png` — gel image with lane, band, and smear region overlays.
- `lane_profiles.png` — per-lane 1-D densitograms.
- `band_smear_fractions.png` — stacked bar chart of band vs. smear content.
- `intensity_comparison.png` — paired bar chart with *p*-value annotation.
- `degradation_index.png` — per-pair Δ smear fraction with 95 % CI.
- `composite_report.png` — multi-panel summary figure (A–D).
