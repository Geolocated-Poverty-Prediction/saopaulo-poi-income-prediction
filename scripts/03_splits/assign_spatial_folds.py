#!/usr/bin/env python3
"""
Stage 03 — assign spatial CV folds and the stripe-based held-out test set.

Implements the stripe-based two-piece split scheme used in the paper:

  1. Held-out test set: two income-representative parallel stripes
     covering ~15% of sectors. The city is cut into `n_stripes` equal
     -sector-count bands perpendicular to a tilted (`stripe_angle_deg`)
     direction; the held-out stripes are chosen so their income
     distribution matches the city-wide distribution (low max-quantile
     bias). A `buffer_km` buffer is enforced between the held-out
     stripes and the training/CV pool; buffer-zone sectors are dropped
     from training/CV.
  2. Rotated spatial blocks: 6 km × 6 km blocks at 4 rotation angles
     (0°, 22.5°, 45°, 67.5°). For each rotation, blocks are assigned
     to one of K = 5 folds via a SEED-deterministic snake-draft.
     Block boundaries provide the spatial buffer, so no train-time
     buffer drop is needed within CV.

A buffered-random K-fold scheme was rejected: in a dense urban grid
(~22 sectors/km²) every fold's buffer covers virtually the whole city,
leaving an empty training set. Rotated blocks sidestep this because
block boundaries are wider than the buffer requirement.

The stripe geometry matters because POI features come from a 2 km query
radius around each sector centroid, so adjacent sectors' feature windows
overlap heavily. Contiguous held-out stripes with a buffer minimise this
leakage across the train/test boundary.

Outputs are written to `data/processed/spatial/holdout/`:

  held_out.csv               CD_SETOR, is_held_out, is_buffer_zone
  folds_rotated_blocks.csv   CD_SETOR, fold_rot0, fold_rot22, fold_rot45, fold_rot67
  stage03_summary.json       Parameters used + sector counts per role / fold / rotation

  figures/stage03/
    stage03_rotated_blocks_combined.png
        Single-canvas figure with all rotation panels + the shared fold
        legend, written at high DPI.

Reproducibility: every random choice flows from `scripts.config.SEED`
via independent child seeds spawned from a single SeedSequence. Re-running
with the same `(SEED, CENSUS_CSV)` produces identical outputs.

Note: the paper's train/val split and its split-map figure are produced
by `scripts/stripe/make_trainval_split.py` and the `fig_*.py`
figure scripts. This script builds the held-out test split those steps
build on; the committed `holdout/` split is the same one it produces.

Usage:
  python scripts/03_splits/assign_spatial_folds.py                 # build the held-out split
  python scripts/03_splits/assign_spatial_folds.py --no-figures    # skip plots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import wkt as swkt
from sklearn.neighbors import BallTree

# Make `scripts.config` importable when invoked as a script.
_REPO_ROOT_PATH = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

from scripts.config import (  # noqa: E402  (import-after-sys.path)
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FIGURES_STAGE03_DIR,
    SEED,
    SPATIAL_DIR,
    normalize_cd_setor,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HELD_OUT_FRACTION = 0.15

# The stripe-based held-out design used in the paper.
# `strategy="stripes"` selects draw_held_out_stripes (equal-count bands
# perpendicular to a tilted direction). Output files are routed to
# `data/processed/spatial/holdout/`.
SPLITS = {
    "holdout": {"buffer_km": 3.0, "strategy": "stripes",
          "n_stripes": 15, "n_held_stripes": 2,
          # Explicit indices: south + north spread across the city so the
          # held-out pair doesn't depend on a SEED-derived random draw
          # happening to cluster. 0 = southernmost stripe, 14 = northernmost.
          # Provenance: these indices and the 15° angle were selected by
          # re-rolling stripe draws against the income-bias gate in an
          # earlier exploratory stage, then fixed here so the split is
          # deterministic. This script therefore records a single
          # accepted attempt (see stage03_summary.json) rather than the
          # re-roll search itself.
          # Stripes 1-13 are the well-populated middle bands; 0 and 14 are
          # anomalous edge bands with sparse sectors, so we avoid them.
          "held_out_stripe_indices": (3, 11),
          # Slight tilt from pure E-W. Stripes are still "mostly horizontal"
          # but visibly rotated; demonstrates the design doesn't depend on
          # perfectly axis-aligned cuts.
          "stripe_angle_deg": 15.0,
          "description": "15 stripes at 15° tilt (held-out: idx 3+11) "
                          "+ 3 km buffer"},
}
DEFAULT_SPLIT = "holdout"

# Default constants below are overridden at runtime per the chosen
# split. Keep BUFFER_KM as a module-level fallback so the helper
# functions that import it still work.
BUFFER_KM = SPLITS[DEFAULT_SPLIT]["buffer_km"]
K_FOLDS = 5
BLOCK_SIZE_KM = 6.0
ROTATION_ANGLES_DEG = (0.0, 22.5, 45.0, 67.5)
# Income-representativeness thresholds. KS-D is sensitive to large n
# (4,000 vs 12,000) so it'd flag tiny practical differences. We use a
# practical-bias metric instead: max percent deviation across canonical
# income quantiles must stay under PRACTICAL_PCT_THRESHOLD; KS is logged
# but is informational only.
KS_INFO_THRESHOLD = 0.10          # informational ("small" effect per Cohen)
PRACTICAL_PCT_THRESHOLD = 10.0    # max | (held-out / city - 1) | × 100 across quantiles
ROTATION_COLS = {0.0: "fold_rot0", 22.5: "fold_rot22",
                 45.0: "fold_rot45", 67.5: "fold_rot67"}

# CRS — EPSG:4674 = SIRGAS 2000 geographic (the census CSV's published CRS);
# EPSG:31983 = SIRGAS 2000 / UTM zone 23S (metric, appropriate for SP).
CRS_GEO = "EPSG:4674"
CRS_METRIC = "EPSG:31983"

# Buffer/block thresholds in metres (used internally; km values above are
# the user-facing knobs).
BUFFER_M = BUFFER_KM * 1_000
BLOCK_SIZE_M = BLOCK_SIZE_KM * 1_000

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_sp_sectors() -> gpd.GeoDataFrame:
    """Load SP-city sectors with metric centroids (EPSG:31983)."""
    df = pd.read_csv(
        CENSUS_CSV, dtype={"CD_SETOR": str},
        usecols=["CD_SETOR", "code_muni", "geometry"],
    )
    sp = df[df["code_muni"] == CENSUS_MUNI_CODE].copy()
    sp["sector_code"] = normalize_cd_setor(sp["CD_SETOR"])
    sp["geometry"] = sp["geometry"].apply(swkt.loads)
    gdf = gpd.GeoDataFrame(sp, geometry="geometry", crs=CRS_GEO).to_crs(CRS_METRIC)
    cents = gdf.geometry.centroid
    gdf["x_m"] = cents.x.values
    gdf["y_m"] = cents.y.values
    return gdf[["sector_code", "geometry", "x_m", "y_m"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Held-out + buffer
# ---------------------------------------------------------------------------


def draw_held_out_stripes(
    gdf: gpd.GeoDataFrame,
    n_stripes: int,
    n_held_stripes: int,
    rng: np.random.Generator,
    held_indices: tuple[int, ...] | None = None,
    stripe_angle_deg: float = 0.0,
) -> tuple[set[str], list[dict]]:
    """Pick `n_held_stripes` out of `n_stripes` equal-count parallel stripes.

    Stripes are equal-sector-count quantile bands perpendicular to the
    direction (cos θ, sin θ) where θ = `stripe_angle_deg`. At θ=0 the
    stripes are pure E-W (cuts along the y axis). Increasing θ tilts the
    stripes — positive angles rotate the stripe boundaries counter-clockwise
    when viewed in standard map orientation (north up).

    Stripes are indexed in the rotated frame from "lowest projection
    value" to "highest". For θ=0 that's south-to-north. For θ=15°, it's
    south-southeast-to-north-northwest, slightly tilted.

    If `held_indices` is supplied, those stripe indices are used directly
    (validated against n_stripes and n_held_stripes). Otherwise
    `n_held_stripes` are picked uniformly at random with `rng`, without
    replacement; sectors in those stripes form the held-out set.

    Orientation rationale: horizontal (E-W) cuts are roughly perpendicular
    to SP's dominant W-rich / E-poor income gradient, so each stripe spans
    the full income mix and the held-out set stays income-representative.

    Returns
    -------
    chunk_codes : set[str]
        Union of sectors in the selected held-out stripes.
    stripes_info : list[dict]
        One dict per stripe (all 15), tagged with `is_held_out`.
    """
    x_arr = gdf["x_m"].values
    y_arr = gdf["y_m"].values
    code_array = gdf["sector_code"].values

    # Project sector centroids onto the stripe-normal direction. For
    # θ=0 the normal is +y (pure E-W stripes); for θ>0 the normal tilts
    # toward +x by θ, so the stripes tilt by -θ in world coords.
    angle_rad = np.deg2rad(stripe_angle_deg)
    proj = -np.sin(angle_rad) * x_arr + np.cos(angle_rad) * y_arr

    # Quantile edges → equal sector count per stripe. Right edge nudged
    # so the topmost sector lands inside the final stripe.
    edges = np.quantile(proj, np.linspace(0, 1, n_stripes + 1))
    edges[-1] = edges[-1] + 1

    # Stripe index per sector: 0 = lowest projection, n_stripes-1 = highest.
    stripe_idx = np.searchsorted(edges[1:-1], proj, side="right")

    # Pick held-out stripe indices — explicit indices override random.
    if n_held_stripes > n_stripes:
        raise ValueError(
            f"n_held_stripes={n_held_stripes} > n_stripes={n_stripes}"
        )
    if held_indices is not None:
        held_stripes = sorted(int(s) for s in held_indices)
        if len(held_stripes) != n_held_stripes:
            raise ValueError(
                f"held_indices has {len(held_stripes)} entries but "
                f"n_held_stripes={n_held_stripes}"
            )
        if any(s < 0 or s >= n_stripes for s in held_stripes):
            raise ValueError(
                f"held_indices {held_stripes} out of range "
                f"[0, {n_stripes-1}]"
            )
        if len(set(held_stripes)) != len(held_stripes):
            raise ValueError(f"held_indices {held_stripes} contain duplicates")
    else:
        held_stripes = sorted(int(s) for s in rng.choice(
            n_stripes, size=n_held_stripes, replace=False,
        ))

    in_held = np.isin(stripe_idx, held_stripes)
    chunk_codes = set(code_array[in_held])

    # Per-stripe diagnostics (all stripes, not just held-out — helpful
    # for QA when the income check fails or fold sizes look skewed).
    # `proj_min_m` / `proj_max_m` are the bounds along the stripe-normal
    # direction (south-north at θ=0, tilted by stripe_angle_deg).
    stripes_info: list[dict] = []
    for s in range(n_stripes):
        mask = stripe_idx == s
        stripes_info.append({
            "stripe_index": int(s),
            "proj_min_m": float(edges[s]),
            "proj_max_m": float(edges[s + 1] - (1 if s == n_stripes - 1 else 0)),
            "stripe_angle_deg": float(stripe_angle_deg),
            "n_sectors": int(mask.sum()),
            "is_held_out": bool(s in held_stripes),
        })

    return chunk_codes, stripes_info


def identify_buffer_zone(
    gdf: gpd.GeoDataFrame, held_out: set[str], buffer_m: float,
) -> set[str]:
    """Mark non-held-out sectors within `buffer_m` of any held-out sector."""
    held_mask = gdf["sector_code"].isin(held_out).values
    if held_mask.sum() == 0:
        return set()
    held_xy = gdf.loc[held_mask, ["x_m", "y_m"]].values
    rest_xy = gdf.loc[~held_mask, ["x_m", "y_m"]].values
    rest_codes = gdf.loc[~held_mask, "sector_code"].values

    tree = BallTree(held_xy, metric="euclidean")
    nn_dist, _ = tree.query(rest_xy, k=1)
    in_buffer = nn_dist.flatten() < buffer_m
    return set(rest_codes[in_buffer])


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------


def assign_rotated_block_folds(
    pool: pd.DataFrame,
    block_size_m: float,
    angle_deg: float,
    k: int,
    rng: np.random.Generator,
) -> tuple[pd.Series, pd.Series]:
    """Returns (fold_per_sector, block_id_per_sector) for one rotation.

    Fold assignment: snake-draft over blocks sorted by sector count
    (descending). The largest block goes to fold 0, the second-largest
    to fold 1, ..., the K-th largest to fold K-1, the (K+1)-th largest
    back to fold K-1, and so on, alternating direction each pass.
    Ties (blocks of identical sector count) are broken using `rng` so
    the assignment remains SEED-reproducible.

    This equalizes fold sector-counts because each fold collects a
    near-uniform sample of block sizes across the ranking. Spatial
    coherence is unaffected — blocks are unchanged; only their fold
    labels change.

    Block-level (not sector-level) CV is used because POI features come
    from a 2 km query radius, so adjacent sectors' features are ~95%
    overlapping by construction. Random sector CV would leak features
    across train/val splits at the ~200 m sector spacing, producing
    optimistic R² that doesn't track held-out generalization.
    """
    angle_rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    # Rotate centroids by -angle so an axis-aligned grid in the rotated frame
    # equals a grid rotated by +angle in the world frame.
    x = pool["x_m"].values
    y = pool["y_m"].values
    x_rot = cos_a * x + sin_a * y
    y_rot = -sin_a * x + cos_a * y

    bx = np.floor(x_rot / block_size_m).astype(np.int64)
    by = np.floor(y_rot / block_size_m).astype(np.int64)
    block_ids = np.array([f"{a},{b}" for a, b in zip(bx, by)])

    unique_blocks, counts = np.unique(block_ids, return_counts=True)
    # Tie-break vector — used only when two blocks have the same size,
    # so that the snake-draft remains deterministic given SEED.
    tie_break = rng.permutation(len(unique_blocks))
    # Sort by (-count, tie_break) so larger blocks come first; ties
    # within a count level are ordered by the RNG-derived tie-break.
    order = sorted(
        range(len(unique_blocks)),
        key=lambda i: (-int(counts[i]), int(tie_break[i])),
    )

    # Snake-draft over k folds:
    #   pass 0:  fold 0, 1, ..., k-1   (left -> right)
    #   pass 1:  fold k-1, k-2, ..., 0 (right -> left)
    #   pass 2:  fold 0, 1, ..., k-1   ...
    block_to_fold: dict[str, int] = {}
    for rank, idx in enumerate(order):
        pass_num = rank // k
        slot = rank % k
        fold = slot if pass_num % 2 == 0 else (k - 1 - slot)
        block_to_fold[str(unique_blocks[idx])] = int(fold)

    fold_per_sector = np.array([block_to_fold[b] for b in block_ids])

    codes = pool["sector_code"].values
    return (
        pd.Series(fold_per_sector, index=codes, name=ROTATION_COLS[angle_deg]),
        pd.Series(block_ids, index=codes, name=f"block_id_rot{int(angle_deg)}"),
    )


# ---------------------------------------------------------------------------
# Feature-overlap diagnostic
# ---------------------------------------------------------------------------


def lens_overlap_fraction(d_m: np.ndarray, r_m: float) -> np.ndarray:
    """Two-disk intersection area / one-disk area, as a fraction in [0, 1].

    For each separation ``d_m`` between two equal-radius (``r_m``) disks,
    returns the fraction of one disk's area that lies inside the other.
    Result is 1 at d=0, 0 at d>=2r.
    """
    d = np.clip(d_m, 0.0, 2.0 * r_m)
    lens = (
        2.0 * r_m**2 * np.arccos(d / (2.0 * r_m))
        - 0.5 * d * np.sqrt(np.maximum(4.0 * r_m**2 - d**2, 0.0))
    )
    return lens / (np.pi * r_m**2)


_EMPTY_SET: frozenset = frozenset()


def build_polygon_adjacency(gdf: gpd.GeoDataFrame) -> dict:
    """Compute the static sector→{touching sector codes} adjacency dict.

    Done once per call to the spatial-folds pipeline; passed into
    `perimeter_feature_overlap(..., adjacency=...)` so per-trial Monte
    Carlo sweeps don't re-run a full sjoin every iteration.
    """
    pairs = gpd.sjoin(
        gdf[["sector_code", "geometry"]],
        gdf[["sector_code", "geometry"]].rename(
            columns={"sector_code": "sector_code_right"}
        ),
        predicate="touches", how="inner",
    )[["sector_code", "sector_code_right"]]
    adj: dict[str, set[str]] = {}
    for a, b in zip(pairs["sector_code"].values,
                    pairs["sector_code_right"].values):
        adj.setdefault(a, set()).add(b)
    return adj


def perimeter_feature_overlap(
    gdf: gpd.GeoDataFrame,
    role: "pd.Series | pd.DataFrame",
    query_radius_m: float = 2_000.0,
    adjacency: dict | None = None,
) -> dict:
    """Perimeter-only feature-window overlap diagnostic.

    Restricts attention to held-out sectors whose polygons share a
    boundary with at least one buffer-zone sector (the held-out
    perimeter) and computes, for each such sector, the lens-area overlap
    fraction between its 2 km query disk and the nearest train/CV
    sector's query disk. Deep-interior held-out sectors are excluded
    because they trivially contribute zero overlap and dilute the mean.

    Parameters
    ----------
    gdf
        GeoDataFrame with columns ``sector_code``, ``geometry``,
        ``x_m``, ``y_m`` (metric centroids). Geometry must be in a
        metric CRS (EPSG:31983 for SP).
    role
        Either a Series mapping ``sector_code`` →
        ``{'train_cv', 'buffer_zone', 'held_out'}`` (legacy form), or
        a DataFrame with columns ``sector_code``, ``is_held_out``,
        ``is_buffer_zone`` (Stage 03 held_out.csv form).
    query_radius_m
        POI query radius in metres; defines the disk size whose
        intersection we measure. Default 2,000 m to match Stage 01.
    adjacency
        Optional sector→{touching sector codes} dict, as produced by
        ``build_polygon_adjacency(gdf)``. When supplied, the costly
        ``sjoin(predicate="touches")`` step is skipped and adjacency
        is resolved via dict lookup. Use for Monte Carlo sweeps where
        the polygon mesh is fixed across trials.

    Returns
    -------
    dict with keys:
        ``perimeter_codes``       : list of held-out sector codes adjacent
                                    to at least one buffer-zone sector
        ``overlap_fraction``      : np.ndarray of per-perimeter-sector
                                    overlap fractions (length =
                                    len(perimeter_codes))
        ``mean_overlap_pct``      : mean overlap as a percent
        ``median_nn_dist_m``      : median nearest-train-neighbour
                                    distance, restricted to perimeter
        ``n_held_total``          : total held-out sectors
        ``n_held_perimeter``      : number of perimeter sectors
        ``query_radius_m``        : echo of input radius
    """
    # Normalise the role argument to a per-sector mapping.
    if isinstance(role, pd.DataFrame):
        df = role[["sector_code", "is_held_out", "is_buffer_zone"]].copy()
        df["role"] = np.where(
            df["is_held_out"], "held_out",
            np.where(df["is_buffer_zone"], "buffer_zone", "train_cv"),
        )
        role_lookup = pd.Series(df["role"].values, index=df["sector_code"].values)
    else:
        role_lookup = pd.Series(role)

    g = gdf.copy()
    g["role"] = g["sector_code"].map(role_lookup)

    held = g[g["role"] == "held_out"]
    buf = g[g["role"] == "buffer_zone"]
    pool = g[g["role"] == "train_cv"]

    out = {
        "perimeter_codes": [],
        "overlap_fraction": np.array([], dtype=float),
        "mean_overlap_pct": float("nan"),
        "median_nn_dist_m": float("nan"),
        "n_held_total": int(len(held)),
        "n_held_perimeter": 0,
        "query_radius_m": float(query_radius_m),
    }
    if len(held) == 0 or len(pool) == 0:
        return out

    # Perimeter held-out sectors: polygons that touch a buffer sector.
    # With no buffer zone (buffer_km = 0), fall back to "held-out
    # sectors that touch a train/CV sector" so the metric is still
    # well-defined.
    neighbour_polys = buf if len(buf) > 0 else pool
    if adjacency is not None:
        target_codes = set(neighbour_polys["sector_code"].values.tolist())
        perim_codes = np.array(
            [c for c in held["sector_code"].values
             if adjacency.get(c, _EMPTY_SET) & target_codes],
            dtype=object,
        )
    else:
        perim_codes = (
            gpd.sjoin(
                held[["sector_code", "geometry"]],
                neighbour_polys[["geometry"]],
                predicate="touches", how="inner",
            )["sector_code"].unique()
        )
    out["perimeter_codes"] = sorted(perim_codes.tolist())
    out["n_held_perimeter"] = len(perim_codes)
    if len(perim_codes) == 0:
        return out

    held_perim = held[held["sector_code"].isin(perim_codes)]
    held_xy = held_perim[["x_m", "y_m"]].values
    pool_xy = pool[["x_m", "y_m"]].values

    nn_dist = BallTree(pool_xy).query(held_xy, k=1)[0].flatten()
    overlap = lens_overlap_fraction(nn_dist, query_radius_m)
    out["overlap_fraction"] = overlap
    out["mean_overlap_pct"] = float(overlap.mean() * 100)
    out["median_nn_dist_m"] = float(np.median(nn_dist))
    return out


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def render_held_out_legend(out_path: Path, ncol: int = 3) -> None:
    """Render a standalone horizontal Training/CV / Buffer zone / Held out
    legend strip, matching the colour scheme used by the fold map."""
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="#a6cee3", label="Training/CV sectors"),
        Patch(facecolor="#fdbf6f", label="Buffer zone sectors"),
        Patch(facecolor="#e31a1c", label="Held out sectors"),
    ]
    fig, ax = plt.subplots(figsize=(12, 1.1), dpi=200)
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol, frameon=False,
              fontsize=24, handlelength=1.6, handleheight=1.3,
              columnspacing=2.4)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_combined_fold_map(
    gdf: gpd.GeoDataFrame,
    rotated_folds: dict[float, pd.Series],
    role: pd.Series,
    out_path: Path,
    angles: tuple[float, ...] | None = None,
    k_folds: int | None = None,
    show_fold_counts: bool = False,
    dpi: int = 220,
) -> None:
    """Combined CV-folds figure — all rotation panels + legend on one canvas.

    All four rotations + the fold legend share one matplotlib canvas at
    high DPI, so there is no per-panel save+scale resampling step.

    ``show_fold_counts`` defaults to ``False``: the per-fold count
    string is wide enough to overflow a 6"-wide panel at the chosen
    title font size and visually collide with the neighbouring panel's
    title.

    Parameters
    ----------
    gdf : GeoDataFrame
        SP sectors (metric, EPSG:31983).
    rotated_folds : dict[float, pd.Series]
        angle in degrees -> per-sector fold lookup (0..K_FOLDS-1).
    role : pd.Series
        Per-sector role; train_cv sectors are coloured by fold, others
        are drawn as a light-grey silhouette for spatial context.
    out_path : Path
        Destination PNG.
    angles : tuple[float, ...] | None
        Rotation panels left-to-right. Defaults to ROTATION_ANGLES_DEG.
    k_folds : int | None
        Number of folds (controls the colormap and legend length).
        Defaults to ``K_FOLDS``.
    show_fold_counts : bool
        Whether to append ``sectors per fold: a, b, c, d, e`` under each
        panel title.
    dpi : int
        Output resolution.
    """
    from matplotlib.patches import Patch

    if angles is None:
        angles = ROTATION_ANGLES_DEG
    if k_folds is None:
        k_folds = K_FOLDS
    n = len(angles)
    if n == 0:
        raise ValueError("plot_combined_fold_map: no rotation angles supplied.")

    cmap = plt.get_cmap("tab10", k_folds)

    fig = plt.figure(figsize=(6 * n, 6.8), dpi=dpi)
    gs = fig.add_gridspec(2, n, height_ratios=[10, 1], hspace=0.02,
                          wspace=0.02)
    for i, angle_deg in enumerate(angles):
        ax = fig.add_subplot(gs[0, i])
        fold_lookup = rotated_folds[angle_deg]
        g = gdf.copy()
        g["role"] = g["sector_code"].map(role)
        g["fold"] = g["sector_code"].map(fold_lookup)

        bg = g[g.role != "train_cv"]
        fg = g[g.role == "train_cv"].copy()
        bg.plot(ax=ax, color="#dddddd", linewidth=0)

        if not fg["fold"].isna().all():
            fg["fold"] = fg["fold"].astype(int) + 1
            fg.plot(column="fold", ax=ax, cmap=cmap, linewidth=0,
                    categorical=True, legend=False)

        per_fold = ", ".join(
            f"{int(fg.loc[fg.fold == k].shape[0]):,}"
            for k in range(1, k_folds + 1)
        )
        if show_fold_counts:
            title = (f"Rotation {angle_deg:g}$^\\circ$\n"
                     f"sectors per fold: {per_fold}")
        else:
            title = f"Rotation {angle_deg:g}$^\\circ$"
        ax.set_title(title, fontsize=22, pad=8)
        ax.set_axis_off()
        ax.set_aspect("equal")

    handles = [Patch(facecolor=cmap(k), label=f"Fold {k + 1}")
               for k in range(k_folds)]
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=handles, loc="center", ncol=k_folds, frameon=False,
        fontsize=24, handlelength=1.6, handleheight=1.3,
        columnspacing=2.4,
    )
    fig.savefig(out_path, bbox_inches="tight", facecolor="white", dpi=dpi)
    plt.close(fig)
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# Income representativeness
# ---------------------------------------------------------------------------


def _load_income_df() -> pd.DataFrame:
    df = pd.read_csv(
        CENSUS_CSV, dtype={"CD_SETOR": str},
        usecols=["CD_SETOR", "code_muni", "income_pc"],
    )
    df = df[df.code_muni == CENSUS_MUNI_CODE].copy()
    df["sector_code"] = normalize_cd_setor(df["CD_SETOR"])
    df["log_income"] = np.log(df["income_pc"])
    return df


def _check_income_representativeness(
    held_out: set[str], pool_codes: set[str], income_df: pd.DataFrame,
) -> dict:
    """Compute max-quantile-bias + KS-D. Returns the income_check dict."""
    try:
        from scipy.stats import ks_2samp
    except ImportError:
        return {"performed": False}

    held_inc_log = income_df[income_df.sector_code.isin(held_out)]["log_income"]
    pool_inc_log = income_df[income_df.sector_code.isin(pool_codes)]["log_income"]
    held_inc = income_df[income_df.sector_code.isin(held_out)]["income_pc"]
    city_inc = income_df["income_pc"]

    ks = ks_2samp(held_inc_log, pool_inc_log)
    check_quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    bias_per_q = {
        f"q{int(q*100):02d}": round(
            (held_inc.quantile(q) - city_inc.quantile(q))
            / city_inc.quantile(q) * 100, 2,
        )
        for q in check_quantiles
    }
    max_abs_bias = max(abs(v) for v in bias_per_q.values())

    return {
        "performed": True,
        "primary_metric": "max abs % deviation across quantiles 5..99",
        "max_abs_pct_bias": float(round(max_abs_bias, 2)),
        "pct_bias_per_quantile": bias_per_q,
        "practical_threshold_pct": PRACTICAL_PCT_THRESHOLD,
        "passes_practical": bool(max_abs_bias <= PRACTICAL_PCT_THRESHOLD),
        "secondary_ks_d": float(ks.statistic),
        "secondary_ks_pvalue": float(ks.pvalue),
        "ks_info_threshold": KS_INFO_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(write_figures: bool = True, split: str = DEFAULT_SPLIT) -> int:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; valid: {list(SPLITS)}")
    cfg = SPLITS[split]
    buffer_km = float(cfg["buffer_km"])
    buffer_m_local = buffer_km * 1_000

    spatial_out = SPATIAL_DIR / f"{split}"
    spatial_out.mkdir(parents=True, exist_ok=True)
    if write_figures:
        FIGURES_STAGE03_DIR.mkdir(parents=True, exist_ok=True)
    fig_suffix = ""

    print(f"\n=== Held-out split ({split}): {cfg['description']} ===")
    print(f"Output: {spatial_out}")

    # Independent RNGs derived from the global SEED. Stream 0 = held-out
    # stripe draw; streams 1..N_ROT = one per rotation. Spawning the full
    # set upfront keeps the stream IDs a stable contract.
    n_rot = len(ROTATION_ANGLES_DEG)
    ss = np.random.SeedSequence(SEED)
    children = ss.spawn(1 + n_rot)
    rng_held = np.random.default_rng(children[0])
    rng_rot = [np.random.default_rng(c) for c in children[1:1 + n_rot]]

    print(f"Seed: {SEED}  |  K folds: {K_FOLDS}  |  buffer: {buffer_km} km  "
          f"|  block: {BLOCK_SIZE_KM} km  |  rotations: {ROTATION_ANGLES_DEG}")

    print(f"\nLoading SP sectors from {CENSUS_CSV.name}...")
    gdf = load_sp_sectors()
    n_total = len(gdf)
    print(f"  {n_total:,} sectors loaded (CRS: {gdf.crs.to_string()}).")

    income_df = _load_income_df()

    # 1. Held-out — income-representative parallel stripes.
    n_stripes = int(cfg["n_stripes"])
    n_held_stripes = int(cfg["n_held_stripes"])
    held_indices = cfg.get("held_out_stripe_indices")
    stripe_angle_deg = float(cfg.get("stripe_angle_deg", 0.0))
    pick_mode = ("explicit indices" if held_indices is not None
                  else "SEED-random")
    orient_desc = ("E-W" if stripe_angle_deg == 0
                    else f"E-W rotated +{stripe_angle_deg:.1f}°")
    print(f"\n[1/2] Drawing held-out across {n_stripes} {orient_desc} "
          f"stripes "
          f"(picking {n_held_stripes} for held-out, {pick_mode}); "
          f"stripes are deterministic given indices+angle.")
    held_out, stripes_info = draw_held_out_stripes(
        gdf, n_stripes, n_held_stripes, rng_held,
        held_indices=held_indices,
        stripe_angle_deg=stripe_angle_deg,
    )
    held_stripe_idxs = [si["stripe_index"] for si in stripes_info
                        if si["is_held_out"]]
    for si in stripes_info:
        marker = "**HELD-OUT**" if si["is_held_out"] else "             "
        print(f"  stripe {si['stripe_index']:>2}: {marker}  "
              f"proj ∈ [{si['proj_min_m']/1000:.1f}, "
              f"{si['proj_max_m']/1000:.1f}] km  "
              f"|  n={si['n_sectors']:>5}")
    print(f"  held-out stripe indices: {held_stripe_idxs}")
    buffer_zone = identify_buffer_zone(gdf, held_out, buffer_m_local)
    pool_codes = set(gdf["sector_code"]) - held_out - buffer_zone
    income_check = _check_income_representativeness(
        held_out, pool_codes, income_df,
    )

    print(f"  total held-out: {len(held_out):,} sectors  "
          f"(target {int(round(HELD_OUT_FRACTION * n_total)):,})")
    print(f"  buffer zone (≤ {buffer_km} km): {len(buffer_zone):,} sectors.")

    pool = gdf[gdf["sector_code"].isin(pool_codes)].reset_index(drop=True)
    print(f"  train/CV pool: {len(pool):,} sectors  ("
          f"{len(pool)/n_total*100:.1f}% of universe).")

    # role lookup used for plotting and the held-out CSV
    role = pd.Series("train_cv", index=gdf["sector_code"].values, name="role")
    role.loc[list(buffer_zone)] = "buffer_zone"
    role.loc[list(held_out)] = "held_out"

    # 2. Rotated spatial blocks — one column per rotation
    print(f"\n[2/2] Rotated spatial blocks ({BLOCK_SIZE_KM} km × {BLOCK_SIZE_KM} km)...")
    rotated_folds = {}
    rotated_block_summary = {}
    for angle_deg, rng in zip(ROTATION_ANGLES_DEG, rng_rot):
        fold, block_ids = assign_rotated_block_folds(
            pool, BLOCK_SIZE_M, angle_deg, K_FOLDS, rng,
        )
        rotated_folds[angle_deg] = fold
        n_blocks = block_ids.nunique()
        size_distrib = fold.value_counts().sort_index().to_dict()
        rotated_block_summary[f"rot{int(angle_deg)}"] = {
            "n_blocks": int(n_blocks),
            "fold_sizes": {int(k): int(v) for k, v in size_distrib.items()},
        }
        print(f"  {angle_deg:>5.1f}°: {n_blocks:>4} blocks, "
              f"fold sizes {size_distrib}")

    # ----- write outputs -----
    print(f"\nWriting CSVs to {spatial_out}...")

    held_df = pd.DataFrame({
        "CD_SETOR": gdf["sector_code"].values,
        "is_held_out": gdf["sector_code"].isin(held_out).astype(bool),
        "is_buffer_zone": gdf["sector_code"].isin(buffer_zone).astype(bool),
    }).sort_values("CD_SETOR")
    held_path = spatial_out / "held_out.csv"
    held_df.to_csv(held_path, index=False)
    print(f"  wrote {held_path}  ({len(held_df):,} rows)")

    rot_df = pd.DataFrame({"CD_SETOR": pool["sector_code"].values})
    for angle_deg in ROTATION_ANGLES_DEG:
        rot_df[ROTATION_COLS[angle_deg]] = rot_df["CD_SETOR"].map(rotated_folds[angle_deg]).astype(int)
    rot_df = rot_df.sort_values("CD_SETOR")
    rot_path = spatial_out / "folds_rotated_blocks.csv"
    rot_df.to_csv(rot_path, index=False)
    print(f"  wrote {rot_path}  ({len(rot_df):,} rows)")

    # Income-representativeness check (computed above).
    if income_check.get("performed"):
        max_abs_bias = income_check["max_abs_pct_bias"]
        ks_d = income_check["secondary_ks_d"]
        passes = income_check["passes_practical"]
        verdict = "PASS" if passes else "FAIL"
        print(f"\nIncome representativeness  max-quantile-bias = "
              f"{max_abs_bias:.2f}%  (threshold ≤ {PRACTICAL_PCT_THRESHOLD}%: "
              f"{verdict})")
        print(f"  KS-D (informational)     = {ks_d:.4f}")
    else:
        print("\nIncome representativeness check skipped (scipy not installed).")

    # Perimeter-only feature-window overlap diagnostic. Restricted to
    # held-out sectors that share a polygon boundary with a buffer-zone
    # sector — the canonical Stage 03 leakage proxy.
    overlap_result = perimeter_feature_overlap(
        gdf, role, query_radius_m=2_000.0,
    )

    summary = {
        "seed": SEED,
        "split": split,
        "split_description": cfg["description"],
        "strategy": "stripes",
        "params": {
            "held_out_fraction": HELD_OUT_FRACTION,
            "n_stripes": cfg.get("n_stripes"),
            "n_held_stripes": cfg.get("n_held_stripes"),
            "held_out_stripe_indices": (
                list(cfg["held_out_stripe_indices"])
                if "held_out_stripe_indices" in cfg else None
            ),
            "stripe_angle_deg": float(cfg.get("stripe_angle_deg", 0.0)),
            "buffer_km": buffer_km,
            "k_folds": K_FOLDS,
            "block_size_km": BLOCK_SIZE_KM,
            "rotation_angles_deg": list(ROTATION_ANGLES_DEG),
        },
        "counts": {
            "total_sectors": int(n_total),
            "held_out": int(len(held_out)),
            "buffer_zone": int(len(buffer_zone)),
            "train_cv_pool": int(len(pool)),
            "train_cv_pool_pct": round(len(pool) / n_total * 100, 2),
        },
        "held_out_stripes": stripes_info,
        "income_representativeness_check": income_check,
        "perimeter_feature_overlap": {
            "n_held_perimeter": int(overlap_result["n_held_perimeter"]),
            "n_held_total": int(overlap_result["n_held_total"]),
            "mean_overlap_pct": (
                round(overlap_result["mean_overlap_pct"], 3)
                if not np.isnan(overlap_result["mean_overlap_pct"])
                else None
            ),
            "median_nn_dist_km": (
                round(overlap_result["median_nn_dist_m"] / 1000.0, 3)
                if not np.isnan(overlap_result["median_nn_dist_m"])
                else None
            ),
            "query_radius_km": overlap_result["query_radius_m"] / 1000.0,
            "definition": (
                "Mean two-disk lens-area overlap between each held-out "
                "sector's 2 km POI query disk and its nearest train/CV "
                "sector's query disk, restricted to held-out sectors "
                "that share a polygon boundary with a buffer-zone "
                "sector. See assign_spatial_folds.perimeter_feature_overlap."
            ),
        },
        "rotated_blocks": rotated_block_summary,
    }
    summary_path = spatial_out / "stage03_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"  wrote {summary_path}")

    # ----- figures -----
    if write_figures:
        print(f"\nWriting figures to {FIGURES_STAGE03_DIR}...")

        # Shared held-out legend strip (Training/CV / Buffer zone / Held out).
        render_held_out_legend(
            FIGURES_STAGE03_DIR / "held_out_legend.png",
            ncol=3,
        )

        # Single-canvas CV-folds figure: all four rotations + the fold
        # legend on one high-DPI canvas (no per-panel save+scale step).
        plot_combined_fold_map(
            gdf, rotated_folds, role,
            out_path=(FIGURES_STAGE03_DIR /
                      f"stage03_rotated_blocks_combined{fig_suffix}.png"),
        )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip rendering the diagnostic PNGs.")
    parser.add_argument("--split", default=DEFAULT_SPLIT,
                        choices=sorted(SPLITS.keys()),
                        help=(
                            "Held-out split: "
                            + " | ".join(f"{k} ({SPLITS[k]['description']})"
                                          for k in sorted(SPLITS.keys()))
                        ))
    args = parser.parse_args()

    sys.exit(main(write_figures=not args.no_figures, split=args.split))
