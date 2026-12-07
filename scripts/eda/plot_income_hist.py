#!/usr/bin/env python3
"""
EDA — per-capita income distribution, raw vs natural-log.

Regenerates the two-panel histogram used to motivate modelling income on
the log scale:

  figures/eda/income_vs_log_income_hist.tiff   (JHDC / T&F submission)
  figures/eda/income_vs_log_income_hist.png    (on-screen preview)

  (a) Raw per-capita income (R$/month), right-skewed, with the median
      marked. The long tail is what makes a linear target ill-behaved.
  (b) Natural-log per-capita income, approximately symmetric, with the
      median marked. Skewness collapses from ~3 to ~0.7, which is why
      the pipeline models log(income_pc).

Data: `income_metropolis_sp_census_2022_final_clean_filtered.csv`,
filtered to the São Paulo municipality universe (`code_muni ==
CENSUS_MUNI_CODE`, ~26,625 sectors). Only strictly-positive incomes are
used (log requires income > 0).

Output formatting follows Taylor & Francis / Journal of Human Development
and Capabilities (JHDC) artwork requirements:
  * TIFF, LZW-compressed.
  * 600 dpi — the T&F minimum for *combination* art (line + text), which
    a labelled histogram is (halftone/colour min is 300 dpi; we exceed
    both).
  * Sized to the T&F full-page/double-column width of 174 mm, so the
    embedded resolution tag reports a correct physical size.

Usage:
  python scripts/eda/plot_income_hist.py

  # Custom input / output directory:
  python scripts/eda/plot_income_hist.py \\
      --census data/income_metropolis_sp_census_2022_final_clean_filtered.csv \\
      --out-dir figures/eda

Dependencies: pandas, numpy, matplotlib, scipy, Pillow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew

# Make `scripts.config` importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.config import (  # noqa: E402  (import-after-sys.path)
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FIGURES_EDA_DIR,
)

# --------------------------------------------------------------------------
# T&F / JHDC artwork parameters
# --------------------------------------------------------------------------
# Full-page / double-column width. T&F standard is 174 mm.
FIG_WIDTH_MM = 174.0
FIG_WIDTH_IN = FIG_WIDTH_MM / 25.4          # ≈ 6.85 in
# Match the legacy figure's ~2.68:1 (two wide panels).
FIG_HEIGHT_IN = FIG_WIDTH_IN / 2.68
DPI = 600                                   # combination art (line + text)

RAW_COLOR = "#3b6fb0"      # blue  (panel a)
LOG_COLOR = "#4a9d5b"      # green (panel b)
MEDIAN_STYLE = dict(color="black", linestyle="--", linewidth=1.0)

# Print-appropriate typography (points).
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.facecolor": "white",
    }
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_income(census_path: Path) -> np.ndarray:
    """Return the strictly-positive per-capita incomes for SP municipality."""
    df = pd.read_csv(
        census_path,
        usecols=["code_muni", "income_pc"],
    )
    sp = df[df["code_muni"] == CENSUS_MUNI_CODE]
    income = sp["income_pc"].to_numpy(dtype=float)
    income = income[np.isfinite(income) & (income > 0)]
    if income.size == 0:
        raise RuntimeError(
            f"No positive income_pc rows for code_muni={CENSUS_MUNI_CODE} "
            f"in {census_path}"
        )
    return income


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------
def plot_income_hist(income: np.ndarray, out_dir: Path) -> Path:
    """Draw the two-panel raw-vs-log income histogram and save TIFF + PNG."""
    log_income = np.log(income)

    med_raw = float(np.median(income))
    med_log = float(np.median(log_income))
    skew_raw = float(skew(income))
    skew_log = float(skew(log_income))
    n = income.size

    fig, (ax_raw, ax_log) = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN)
    )

    # (a) raw income
    ax_raw.hist(income, bins=60, color=RAW_COLOR, edgecolor="white", linewidth=0.2)
    ax_raw.axvline(med_raw, **MEDIAN_STYLE, label=f"Median R${med_raw:,.0f}")
    ax_raw.set_title(f"(a) Income (skewness = {skew_raw:.2f})")
    ax_raw.set_xlabel("Income (R$/month)")
    ax_raw.set_ylabel("Number of sectors")
    ax_raw.legend(frameon=False, loc="upper right")

    # (b) log income
    ax_log.hist(log_income, bins=60, color=LOG_COLOR, edgecolor="white", linewidth=0.2)
    ax_log.axvline(med_log, **MEDIAN_STYLE, label=f"Median {med_log:.2f}")
    ax_log.set_title(f"(b) log(income) (skewness = {skew_log:.2f})")
    ax_log.set_xlabel("log (income)")
    ax_log.set_ylabel("Number of sectors")
    ax_log.legend(frameon=False, loc="upper right")

    for ax in (ax_raw, ax_log):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (a) only: keep every tick mark, but label every other one. At the
    # 174 mm printed width the six-figure R$ values (100000/120000/140000)
    # otherwise run into each other.
    fig.canvas.draw()
    lo, hi = ax_raw.get_xlim()
    ticks = [t for t in ax_raw.get_xticks() if lo <= t <= hi]
    texts = [
        t.get_text()
        for t in ax_raw.get_xticklabels()
        if lo <= t.get_position()[0] <= hi
    ]
    ax_raw.set_xticks(ticks)
    ax_raw.set_xticklabels(
        [lab if i % 2 == 0 else "" for i, lab in enumerate(texts)]
    )

    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    tiff_path = out_dir / "income_vs_log_income_hist.tiff"
    png_path = out_dir / "income_vs_log_income_hist.png"

    # TIFF for submission: LZW compression + embedded 600-dpi resolution tag.
    fig.savefig(
        tiff_path,
        dpi=DPI,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    # PNG preview.
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    # Flatten to RGB on white — T&F production discourages an alpha channel.
    from PIL import Image

    with Image.open(tiff_path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.split()[-1])
            bg.save(tiff_path, compression="tiff_lzw", dpi=(DPI, DPI))

    print(f"n sectors (income > 0): {n:,}")
    print(f"median income: R${med_raw:,.0f} | median log: {med_log:.2f}")
    print(f"skewness raw: {skew_raw:.2f} | skewness log: {skew_log:.2f}")
    print(f"wrote {tiff_path}")
    print(f"wrote {png_path}")
    return tiff_path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, default=CENSUS_CSV)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_EDA_DIR)
    args = parser.parse_args(argv)

    income = load_income(args.census)
    plot_income_hist(income, args.out_dir)


if __name__ == "__main__":
    main()
