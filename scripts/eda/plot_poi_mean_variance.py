"""Per-POI-type mean vs variance scatter across the 26,625 SP sectors.

Supports the variance-stabilization (sqrt) argument for NMF in
draft_51926.tex: if the 386 POI-type columns are approximately
Poisson, their cross-sector variance should scale linearly with their
mean, and a sqrt transform stabilizes the variance.

Output: figures/eda/eda_poi_mean_variance.png
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "data" / "processed" / "features" / "sector_poi_type_counts.csv"
OUT = REPO_ROOT / "figures" / "eda" / "eda_poi_mean_variance.png"


def main() -> None:
    df = pd.read_csv(SRC)
    X = df.drop(columns=["CD_SETOR", "n_pois"])
    print(f"matrix: {X.shape}")

    mu = X.mean(axis=0).values
    var = X.var(axis=0, ddof=0).values
    pos = (mu > 0) & (var > 0)

    slope, intercept = np.polyfit(np.log10(mu[pos]), np.log10(var[pos]), 1)
    ratio = var[pos] / mu[pos]
    print(f"log-log slope: {slope:.3f}  intercept: {intercept:.3f}")
    print(
        f"variance/mean ratio: median={np.median(ratio):.2f}  "
        f"q25={np.quantile(ratio, .25):.2f}  q75={np.quantile(ratio, .75):.2f}  "
        f"max={ratio.max():.2f}"
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(
        mu[pos], var[pos], s=14, alpha=0.45, edgecolor="none",
        color="#1f4e79", label=f"POI types (n={pos.sum()})",
    )

    x_ref = np.logspace(np.log10(mu[pos].min()), np.log10(mu[pos].max()), 100)
    ax.plot(x_ref, x_ref, "k--", lw=1, label=r"Poisson: $\sigma^2 = \mu$")
    ax.plot(
        x_ref, 10 ** intercept * x_ref ** slope,
        color="#c0392b", lw=1.2, label=f"OLS fit: slope = {slope:.2f}",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Per-type mean across sectors")
    ax.set_ylabel("Per-type variance across sectors")
    ax.set_title("POI-type mean vs variance (n = 26,625 sectors, 386 types)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.4)

    top_idx = np.argsort(mu[pos])[-5:]
    names = X.columns[pos][top_idx]
    for i, name in zip(top_idx, names):
        ax.annotate(
            name, (mu[pos][i], var[pos][i]), fontsize=7,
            xytext=(4, 3), textcoords="offset points", color="#333",
        )

    os.makedirs(OUT.parent, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUT, dpi=160)
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
