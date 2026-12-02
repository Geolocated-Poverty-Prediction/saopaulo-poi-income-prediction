#!/usr/bin/env python3
"""LISA (local Moran's I) on held-out residuals — the geography of error.

The global Moran's I in ``moran_residuals.py`` establishes THAT the
held-out residuals are spatially clustered. This script establishes WHERE,
which is what a results section can actually say something about: it
labels each held-out sector as belonging to a cluster of over-prediction
(HH), a cluster of under-prediction (LL), or a spatial outlier (HL / LH),
and cross-tabs those labels against income, distance from the centre, POI
count and latitude band.

Conventions follow ``moran_residuals.py`` exactly so the two are
readable side by side:
  * residual = y_pred_log - y_true_log, so a POSITIVE residual is an
    OVER-prediction. HH is therefore a cluster where the model reads the
    neighbourhood as richer than the census does;
  * row-standardised k-nearest-neighbour weights (k=8) on sector
    centroids, built with BallTree — no PySAL dependency;
  * census geometry read as EPSG:4674 and projected to EPSG:31983;
  * SEED from scripts.config.

It differs from the global script in the permutation scheme. Global
Moran's I is tested by permuting the whole residual vector; LISA uses
CONDITIONAL permutation, holding each sector's own residual fixed and
resampling only its neighbours, which is the standard local test. The
reported ``p_sim`` follows PySAL's convention: the count of permuted
I_i at least as extreme as observed, folded to the smaller tail, as
(count + 1) / (n_permutations + 1).

Significance. ``p_sim`` is one-tailed in whichever direction the observed
I_i falls, so ``p_sim < 0.05`` is effectively a two-sided test at 0.10;
on pure noise it flags about 10% of sectors. With one test per held-out
sector (n=3,550) that inflates the cluster map further. Sectors are
therefore classified on a two-sided p (2 x p_sim, capped at 1) with a
Benjamini-Hochberg false-discovery-rate correction across all held-out
sectors: at the default alpha=0.05, at most 5% of the sectors labelled as
clusters or outliers are expected to be false. ``--correction none``
reproduces the uncorrected PySAL-style labels for comparison. The default
9,999 permutations give a p floor of 0.0001, fine enough for the FDR step
to separate sectors (at 999 the floor of 0.001 is coarse relative to the
BH threshold alpha / n = 1.4e-5 for the smallest p).

Neighbour draws are with replacement from the other n-1 sectors. At
n=3,550 and k=8 this is indistinguishable from PySAL's
without-replacement draw and keeps the test vectorised.

Needs geopandas / shapely / sklearn — runs in your local env, not the
sandbox. Reads the predictions dumped by ``dump_predictions.py``;
override the input/output names with ST_PRED / ST_HELD / ST_LISA_OUT /
ST_FIG_OUT, as ``run_stripe_trainval_results.sh`` does.

Outputs:
  data/processed/models/stage05_lisa_residuals_<tag>.csv   per-sector labels
  data/processed/models/stage05_lisa_summary_<tag>.csv     per-class summary
  figures/stripe/lisa_residuals_<tag>.png                  diagnostic cluster map

Run from repo root (after dump_predictions.py):
    ST_PRED=stage05_holdout_predictions_trainval.csv \
    ST_HELD=stage05_holdout_results_trainval.csv \
    ST_LISA_OUT=stage05_lisa_residuals_trainval.csv \
    ST_FIG_OUT=lisa_residuals_trainval.png \
    python scripts/stripe/lisa_residuals.py
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely.wkt as swkt
from sklearn.neighbors import BallTree

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FEATURES_DIR,
    FIGURES_DIR,
    PROCESSED_DIR,
    SEED,
    normalize_cd_setor,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MODELS_DIR = PROCESSED_DIR / "models"
FIG_DIR = FIGURES_DIR / "stripe"

PRED = MODELS_DIR / os.environ.get(
    "ST_PRED", "stage05_holdout_predictions_stripe.csv"
)
HELD = MODELS_DIR / os.environ.get(
    "ST_HELD", "stage05_holdout_results_stripe.csv"
)
OUT = MODELS_DIR / os.environ.get(
    "ST_LISA_OUT", "stage05_lisa_residuals_stripe.csv"
)
FIG_OUT = FIG_DIR / os.environ.get("ST_FIG_OUT", "lisa_residuals_stripe.png")

# São Paulo city centre, Praça da Sé (WGS84 / SIRGAS are equivalent here).
CENTRE_LON, CENTRE_LAT = -46.6333, -23.5505
PROJ_CRS = "EPSG:31983"
N_BANDS = 10

# Diverging RdBu (ColorBrewer, colourblind-safe), matching panel (d) of
# obs_pred_error_lisa_panels.py so the diagnostic and the paper figure
# read the same. Warm = high-high = over-prediction.
CLASS_STYLE = {
    "HH over-prediction cluster": ("#ca0020", None, "none", 0.0),
    "LL under-prediction cluster": ("#0571b0", None, "none", 0.0),
    "HL over-prediction outlier": ("#f4a582", None, "none", 0.0),
    "LH under-prediction outlier": ("#92c5de", None, "none", 0.0),
    "not significant": ("#e6e6e6", None, "none", 0.0),
}

# Sectors outside the held-out stripes, drawn as context.
CITY_FILL = "#f5f5f5"


def knn_index(xy: np.ndarray, k: int) -> np.ndarray:
    """Indices of each point's k nearest neighbours, self excluded."""
    tree = BallTree(xy, metric="euclidean")
    _, idx = tree.query(xy, k=k + 1)  # +1: first neighbour is self
    return idx[:, 1:]


def local_morans_i(
    z: np.ndarray, nbr: np.ndarray, n_perm: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local Moran's I per observation, with conditional-permutation p.

    ``z`` is mean-centred; ``nbr`` is the (n, k) neighbour-index array.
    Row-standardised weights make the spatial lag the plain mean of a
    sector's k neighbours, so no weight matrix is materialised.

    Returns (I_i, lag, p_sim).
    """
    n, k = nbr.shape
    m2 = float(z @ z) / n
    lag = z[nbr].mean(axis=1)
    I = (z / m2) * lag

    rng = np.random.default_rng(seed)
    self_idx = np.arange(n)[:, None]
    ge = np.zeros(n, dtype=np.int64)
    for _ in range(n_perm):
        # Draw k neighbours per sector from the other n-1 sectors.
        draw = rng.integers(0, n - 1, size=(n, k))
        draw += draw >= self_idx          # skip self
        I_perm = (z / m2) * z[draw].mean(axis=1)
        ge += I_perm >= I

    # PySAL's p_sim: fold to the smaller tail.
    larger = np.where(ge > n_perm / 2, n_perm - ge, ge)
    return I, lag, (larger + 1.0) / (n_perm + 1.0)


def two_sided(p_sim: np.ndarray) -> np.ndarray:
    """Two-sided permutation p from PySAL's folded one-tailed p_sim."""
    return np.minimum(1.0, 2.0 * p_sim)


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values).

    q_(i) = min over j >= i of (m / j) * p_(j), capped at 1, returned in
    the input order. A sector is significant at FDR level alpha iff
    q <= alpha, which is the BH step-up rule p_(k) <= (k / m) * alpha.
    """
    m = len(p)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def classify(z: np.ndarray, lag: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Quadrant label, with non-significant sectors collapsed to one class."""
    out = np.full(len(z), "not significant", dtype=object)
    out[sig & (z > 0) & (lag > 0)] = "HH over-prediction cluster"
    out[sig & (z < 0) & (lag < 0)] = "LL under-prediction cluster"
    out[sig & (z > 0) & (lag < 0)] = "HL over-prediction outlier"
    out[sig & (z < 0) & (lag > 0)] = "LH under-prediction outlier"
    return out


def pick_finalist(pred: pd.DataFrame, method: str | None) -> tuple[str, int, str]:
    """Top held-out R² finalist (optionally within a method). Mirrors
    moran_residuals._pick_finalist."""
    if HELD.exists():
        held = pd.read_csv(HELD)
        held = held[held["split"] == "holdout"]
        if method:
            held = held[held["method"] == method]
        if not held.empty:
            top = held.sort_values("holdout_r2", ascending=False).iloc[0]
            return str(top["method"]), int(top["k"]), str(top["model"])
    sub = pred[pred["method"] == method] if method else pred
    row = sub.drop_duplicates(["method", "k", "model"]).iloc[0]
    return str(row["method"]), int(row["k"]), str(row["model"])


def load_geometry() -> gpd.GeoDataFrame:
    """Sector polygons in EPSG:31983, with centroid coords and strata."""
    geo = pd.read_csv(
        CENSUS_CSV,
        dtype={"CD_SETOR": str},
        usecols=["CD_SETOR", "code_muni", "income_pc", "geometry"],
    )
    geo = geo[geo["code_muni"] == CENSUS_MUNI_CODE].copy()
    geo["key"] = normalize_cd_setor(geo["CD_SETOR"])
    geo["geometry"] = geo["geometry"].apply(swkt.loads)
    gdf = gpd.GeoDataFrame(geo, geometry="geometry", crs="EPSG:4674").to_crs(PROJ_CRS)

    cents = gdf.geometry.centroid
    gdf["x_m"], gdf["y_m"] = cents.x.values, cents.y.values

    centre = (
        gpd.GeoSeries.from_xy([CENTRE_LON], [CENTRE_LAT], crs="EPSG:4326")
        .to_crs(PROJ_CRS)
        .iloc[0]
    )
    gdf["dist_centre_km"] = (
        np.hypot(gdf["x_m"] - centre.x, gdf["y_m"] - centre.y) / 1000.0
    )

    # Equal-width latitude bands, numbered north to south, matching
    # scripts/03_splits/check_holdout_coverage.py so the two read together.
    edges = np.linspace(gdf["y_m"].min(), gdf["y_m"].max(), N_BANDS + 1)
    band = np.digitize(gdf["y_m"], edges[1:-1], right=True)
    gdf["lat_band"] = (N_BANDS - 1 - band) + 1

    pois = pd.read_csv(
        FEATURES_DIR / "sector_poi_type_counts.csv",
        usecols=["CD_SETOR", "n_pois"],
        dtype={"CD_SETOR": str},
    )
    pois["key"] = normalize_cd_setor(pois["CD_SETOR"])
    return gdf.merge(pois[["key", "n_pois"]], on="key", how="left")


def make_figure(gdf: gpd.GeoDataFrame, held: gpd.GeoDataFrame, path: Path,
                label: str, sig_label: str) -> None:
    """LISA cluster map on the conventional diverging palette."""
    fig, ax = plt.subplots(figsize=(7.5, 8))
    gdf.plot(ax=ax, color=CITY_FILL, linewidth=0, edgecolor="none")

    for name, (fill, hatch, edge, lw) in CLASS_STYLE.items():
        sub = held[held["lisa_class"] == name]
        if sub.empty:
            continue
        sub.plot(ax=ax, color=fill, hatch=hatch, linewidth=lw, edgecolor=edge)

    ax.set_axis_off()
    ax.set_title(
        f"Held-out residual clusters, {label}\n"
        f"(LISA, 8-NN weights, conditional permutation, {sig_label})",
        fontsize=10,
    )
    handles = [
        Patch(facecolor=f, hatch=h, edgecolor="0.25", label=n)
        for n, (f, h, _e, _l) in CLASS_STYLE.items()
    ]
    handles.append(
        Patch(facecolor=CITY_FILL, edgecolor="0.25",
              label="not in held-out set")
    )
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--k", type=int, default=8,
                    help="number of nearest neighbours (default 8)")
    ap.add_argument("--n-permutations", type=int, default=9999,
                    help="conditional-permutation replicates (default 9999)")
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="FDR level (or plain p cutoff with --correction "
                         "none) for cluster labels (default 0.05)")
    ap.add_argument("--correction", choices=("fdr", "none"), default="fdr",
                    help="fdr (default): two-sided p, Benjamini-Hochberg "
                         "across held-out sectors. none: PySAL-style "
                         "p_sim < alpha, uncorrected")
    ap.add_argument("--method", default=None,
                    help="restrict to a method (raw/pca/nmf); default is the "
                         "top held-out finalist")
    args = ap.parse_args()

    if not PRED.exists():
        raise FileNotFoundError(f"missing {PRED} — run dump_predictions.py first.")
    pred = pd.read_csv(PRED, dtype={"CD_SETOR": str})

    method, k, model = pick_finalist(pred, args.method)
    sub = pred[(pred["method"] == method) & (pred["k"] == k)
               & (pred["model"] == model)].copy()
    if sub.empty:
        raise SystemExit(f"no predictions for holdout/{method}/K={k}/{model}")
    sub["key"] = normalize_cd_setor(sub["CD_SETOR"])
    sub["residual"] = sub["y_pred_log"] - sub["y_true_log"]
    label = f"{method.upper()} K={k}, {model.upper()}"
    print(f"LISA on holdout/{method}/K={k}/{model} — {len(sub):,} held-out residuals")

    print("  loading sector geometry...")
    gdf = load_geometry()
    held = gdf.merge(sub[["key", "residual"]], on="key", how="inner")
    if len(held) < len(sub):
        print(f"  warning: {len(sub) - len(held)} sectors missing geometry; dropped")
    print(f"  {len(held):,} held-out sectors with geometry")

    xy = held[["x_m", "y_m"]].to_numpy(float)
    resid = held["residual"].to_numpy(float)
    z = resid - resid.mean()

    print(f"  building {args.k}-NN neighbour index...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nbr = knn_index(xy, args.k)

    print(f"  running {args.n_permutations:,} conditional permutations...")
    I, lag, p = local_morans_i(z, nbr, args.n_permutations, SEED)
    held["lisa_I"] = I
    held["lisa_lag"] = lag
    held["lisa_p_sim"] = p
    held["lisa_p_two_sided"] = two_sided(p)
    held["lisa_q_fdr"] = bh_adjust(held["lisa_p_two_sided"].to_numpy())
    if args.correction == "fdr":
        sig = held["lisa_q_fdr"].to_numpy() <= args.alpha
        sig_label = f"two-sided, BH FDR {args.alpha:g}"
    else:
        sig = p < args.alpha
        sig_label = f"p_sim < {args.alpha:g}, uncorrected"
    held["lisa_class"] = classify(z, lag, sig)
    print(f"  significance: {sig_label}; {int(sig.sum()):,} of {len(held):,} "
          f"sectors significant ({sig.mean() * 100:.1f}%)")

    cols = ["CD_SETOR", "key", "residual", "lisa_I", "lisa_lag", "lisa_p_sim",
            "lisa_p_two_sided", "lisa_q_fdr", "lisa_class", "income_pc", "n_pois", "dist_centre_km", "lat_band"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    held[cols].to_csv(OUT, index=False)

    g = held.groupby("lisa_class")
    summary = pd.DataFrame({
        "n_sectors": g.size(),
        "pct_of_held_out": g.size() / len(held) * 100,
        "mean_residual_log": g["residual"].mean(),
        "median_income_pc": g["income_pc"].median(),
        "median_poi_count": g["n_pois"].median(),
        "median_dist_centre_km": g["dist_centre_km"].median(),
        "median_lat_band": g["lat_band"].median(),
    }).reset_index()
    summary_path = Path(str(OUT).replace("lisa_residuals", "lisa_summary"))
    summary.to_csv(summary_path, index=False)

    print(f"\n=== Held-out residual clusters ({label}; {sig_label}) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_figure(gdf, held, FIG_OUT, label, sig_label)

    print(f"\n[stripe] wrote {OUT}")
    print(f"[stripe] wrote {summary_path}")
    print(f"[stripe] wrote {FIG_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
