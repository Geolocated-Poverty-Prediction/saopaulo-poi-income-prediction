#!/usr/bin/env python3
"""
Stage 04 EDA — visualize decomposition components.

Fits PCA and NMF on the full train pool at K = 5 components and
produces one combined figure per method, five columns × two rows each
(maps + word clouds or PCA bar charts):

  figures/stage04/stage04_components_combined_{pca,nmf}.png

These are *diagnostic* visualisations — fit on the full train pool, not
per-fold. The actual modelling pipeline uses
`scripts/04_analysis/decompose_features.py` which respects the train-only
fit invariant per CV fold and may use a larger K (e.g., 20).

Component display order:
  PCA → first by explained variance (sklearn natural ordering)
  NMF → first by total sector activation (most-firing component first)

Usage:
  python scripts/04_analysis/visualize_decompositions.py               # both methods
  python scripts/04_analysis/visualize_decompositions.py --method pca  # one method
  python scripts/04_analysis/visualize_decompositions.py --method nmf  # single (method) figure
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from shapely import wkt as swkt
from sklearn.decomposition import NMF, PCA
from sklearn.exceptions import ConvergenceWarning
from wordcloud import WordCloud

# 5 distinct hues — one per component slot. Chosen for max visual separation
# under the cividis-ish project palette. Tweak here if you want a different
# colour story.
COMPONENT_COLORS = [
    "#1f77b4",   # steel blue
    "#d62728",   # crimson
    "#2ca02c",   # forest green
    "#ff7f0e",   # orange
    "#9467bd",   # violet
]

# Per-method colour palettes. PCA keeps its diverging red-white-blue
# (signed scores need a sign convention; deviating from the standard
# red/blue would confuse). NMF uses bright "primary" hues (red, blue,
# green, orange, purple), with each component keeping its own hue so
# individual components stay visually distinguishable.
NMF_COMPONENT_COLORS = [
    "#e41a1c",   # bright red
    "#1f78b4",   # bright blue
    "#33a02c",   # bright green
    "#ff7f00",   # bright orange
    "#6a3d9a",   # bright purple
]

METHOD_PALETTES = {
    "nmf": NMF_COMPONENT_COLORS,
}

_REPO_ROOT_PATH = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_PATH))

from scripts.config import (  # noqa: E402
    CENSUS_CSV,
    CENSUS_MUNI_CODE,
    FEATURES_DIR,
    FIGURES_STAGE04_DIR,
    NMF_MAX_ITER,
    SEED,
    SPATIAL_DIR,
    normalize_cd_setor,
)

K_COMPONENTS = 5      # Both methods fit at K=5 for visualization.
# The per-fold modelling pipeline (decompose_features.py)
# may use a larger K — e.g., 20 — picked by Stage 05.
TOP_N_FOR_VIZ = 5     # Equal to K, so every component is shown.
TOP_TYPES_PER_COMP = 15  # for bar plots (was 12 for word clouds)
BAR_COLOR_POS = "#2ca02c"   # green for positive loadings
BAR_COLOR_NEG = "#d62728"   # red for negative loadings
DEFAULT_SPLITS = ["holdout"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_train_data(split: str):
    """Load the named split's train-pool features + sector geometries.

    Returns held_out_keys explicitly so plotters can mask held-out
    sectors out of feature-space visualisations (held-out viz would
    technically violate the test-is-sacred rule).
    """
    spatial = SPATIAL_DIR / f"{split}"
    held = pd.read_csv(spatial / "held_out.csv", dtype={"CD_SETOR": str})
    held["key"] = normalize_cd_setor(held["CD_SETOR"])
    pool_keys = set(held[~held.is_held_out & ~held.is_buffer_zone]["key"])
    held_out_keys = set(held[held.is_held_out]["key"])

    feats = pd.read_csv(FEATURES_DIR / "sector_poi_type_counts.csv",
                        dtype={"CD_SETOR": str})
    feats["key"] = normalize_cd_setor(feats["CD_SETOR"])
    feature_cols = [c for c in feats.columns
                    if c not in {"CD_SETOR", "n_pois", "key"}]

    census = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                         usecols=["CD_SETOR", "code_muni", "geometry"])
    sp = census[census.code_muni == CENSUS_MUNI_CODE].copy()
    sp["key"] = normalize_cd_setor(sp["CD_SETOR"])
    sp["geometry"] = sp["geometry"].apply(swkt.loads)
    geo = gpd.GeoDataFrame(sp[["key", "geometry"]],
                           geometry="geometry", crs="EPSG:4674")

    return feats, feature_cols, pool_keys, held_out_keys, geo


# ---------------------------------------------------------------------------
# Decompositions
# ---------------------------------------------------------------------------


def fit_one_method(method: str, X_train_log: np.ndarray, X_train_raw: np.ndarray,
                   k: int = K_COMPONENTS):
    """Fit a single method on the appropriate train matrix.

    Preprocessing matches `decompose_features.py` (the canonical Stage 04
    fitter): PCA on log1p, NMF on sqrt (variance-stabilizing for counts —
    changed 2026-05-15 from log1p).
    """
    print(f"  fitting {method.upper()}...", flush=True)
    if method == "pca":
        return PCA(n_components=k, random_state=SEED).fit(X_train_log)
    if method == "nmf":
        X_train_sqrt = np.sqrt(X_train_raw.astype(np.float64))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d = NMF(n_components=k, init="nndsvd", max_iter=NMF_MAX_ITER,
                    random_state=SEED).fit(X_train_sqrt)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise RuntimeError(
                f"NMF K={k} did not converge within max_iter={NMF_MAX_ITER}; "
                f"raise NMF_MAX_ITER in scripts/config.py"
            )
        return d
    raise ValueError(f"unknown method: {method}")


def transform_all(method: str, decomp, X_log: np.ndarray, X_raw: np.ndarray) -> np.ndarray:
    if method == "nmf":
        return decomp.transform(np.sqrt(X_raw.astype(np.float64)))
    return decomp.transform(X_log)


def top_5_components(method: str, decomp, Z_all: np.ndarray) -> list[int]:
    """Pick the indices of the K=5 components in display order.

    With K = TOP_N_FOR_VIZ this returns all components — the ordering
    is just how they're laid out left→right. PCA orders by descending
    explained variance (sklearn's natural order); NMF orders by total
    sector activation (most-firing component first).
    """
    n = Z_all.shape[1]
    n_top = min(TOP_N_FOR_VIZ, n)
    if method == "pca":
        return [int(i) for i in range(n_top)]
    if method == "nmf":
        weights = Z_all.sum(axis=0)
        return [int(i) for i in np.argsort(weights)[::-1][:n_top]]
    raise ValueError(method)


def component_loadings(method: str, decomp, feature_names: list[str], comp_idx: int) -> pd.Series:
    """Return a series of (type → loading) for one component."""
    if method in {"pca", "nmf"}:
        loadings = decomp.components_[comp_idx]
    else:
        raise ValueError(f"unknown method: {method}")
    return pd.Series(loadings, index=feature_names)


# ---------------------------------------------------------------------------
# Plots — maps
# ---------------------------------------------------------------------------


def _make_intensity_cmap(color: str) -> LinearSegmentedColormap:
    """Two-stop colormap white → `color`. Sector activation = intensity of color."""
    return LinearSegmentedColormap.from_list(f"intensity_{color}", ["#ffffff", color])


# Diverging palette for PCA's signed scores. Red = negative, white at 0,
# blue = positive. Same colormap is used for every PCA panel so the sign
# convention is consistent across components; the column hue lives only
# in the title strip for identification.
PCA_DIVERGING_NEG = "#d62728"   # crimson — negative scores
PCA_DIVERGING_POS = "#1f77b4"   # steel blue — positive scores
_PCA_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "pca_signed",
    [PCA_DIVERGING_NEG, "#ffffff", PCA_DIVERGING_POS],
)


def _color_func_for(color: str):
    """Return a wordcloud color_func that paints every word in `color`."""
    def _f(word, font_size, position, orientation, random_state=None, **kwargs):
        return color
    return _f


def plot_combined_components(
    method: str, decomp, Z_all: np.ndarray, top_idx: list[int],
    feats_df: pd.DataFrame, geo: gpd.GeoDataFrame, feature_names: list[str],
    held_out_keys: set, out_path: Path,
    mask_held_out: bool = False,
    component_correlations: dict | None = None,
):
    """5 columns × 2 rows: top row = maps coloured by component-specific
    intensity, bottom row = word clouds in the same colour.

    The decomposition is fit train-only — that's where the methodological
    invariant lives. Held-out sectors are *projected* through the train-fit
    decomposition (Stage 05 will need to do this for prediction anyway).

    Visualisation defaults to showing held-out scores too, so the maps
    convey the full spatial structure of each component. If you want a
    strict "test is sacred" diagnostic that doesn't expose held-out
    feature-space structure, pass `mask_held_out=True` and held-out
    chunks will render grey.

    For PCA, sector scores are signed and are mapped with their sign on a
    diverging colour scale centred at 0 (symmetric limits at the 99th
    percentile of |score|). For NMF, scores are non-negative and use a
    sequential scale from 0.
    """
    n_top = len(top_idx)

    feats_df = feats_df.copy()
    held_mask_arr = feats_df["key"].isin(held_out_keys).values
    for i, idx in enumerate(top_idx):
        # PCA scores keep their sign; NMF are non-negative by construction.
        s = Z_all[:, idx].astype(np.float64)
        if mask_held_out:
            s[held_mask_arr] = np.nan
        feats_df[f"comp{i}"] = s
    gdf = geo.merge(feats_df[["key"] + [f"comp{i}" for i in range(n_top)]],
                    on="key", how="left")

    # PCA gets a two-row component layout (3 + 2) so each component
    # panel gets ~67% more width than the 1×5 strip provides. Components
    # 4 and 5 in the second row are centred horizontally by offsetting
    # their column span by one half-unit in a 6-col GridSpec. NMF
    # stay 1×5 because their wordcloud + map fit comfortably at that
    # density.
    #
    # Per-component subplot pair (map on top, bars/wordcloud below):
    #   PCA   -> 4 GridSpec rows × 6 cols; each component spans 2 cols.
    #            Row-1 components live at cols [0:2], [2:4], [4:6];
    #            row-2 components live at cols [1:3], [3:5] (centred).
    #            Map row taller, bar-chart row taller than before.
    #   NMF   -> 2 subplot rows × 5 cols (1 component per col).
    if method == "pca":
        # 5-row × 12-col GridSpec layout. Finer col granularity (12
        # instead of 6) lets the bar charts render at half the map
        # width, centred under each map — bars at full map-width were
        # overpowering the figure. Each component's map spans 4 cols
        # and its bar chart spans 2 cols centred within those 4.
        # Row 2 is a thin spacer between the two component-rows.
        per_comp_w = 13
        per_comp_h = 18
        h_ratios = [2.4, 3.0, 1.0, 2.4, 3.0]
        fig = plt.figure(figsize=(per_comp_w * 3, per_comp_h * 2 + 8), dpi=130)
        gs = fig.add_gridspec(5, 12, height_ratios=h_ratios,
                              hspace=0.08, wspace=0.25)
        # Component slot → (map_gridspec, bar_gridspec).
        # Top row (3 components, each spans 4 cols; bars centred 2 cols):
        #   comp 1: map [0:4],  bar [1:3]
        #   comp 2: map [4:8],  bar [5:7]
        #   comp 3: map [8:12], bar [9:11]
        # Bottom row (2 components, centred between the 3 above):
        #   comp 4: map [2:6],  bar [3:5]
        #   comp 5: map [6:10], bar [7:9]
        slot_specs = [
            (gs[0, 0:4], gs[1, 1:3]),
            (gs[0, 4:8], gs[1, 5:7]),
            (gs[0, 8:12], gs[1, 9:11]),
            (gs[3, 2:6], gs[4, 3:5]),
            (gs[3, 6:10], gs[4, 7:9]),
        ]
        axes = None  # PCA uses GridSpec directly, not the axes array
    else:
        n_cols = n_top
        n_comp_rows = 1
        # Narrower per-panel width than PCA: NMF wordclouds are
        # square (aspect="equal"), so a wide slot leaves big horizontal
        # whitespace on either side of each wordcloud. Tighter slots
        # let adjacent components sit closer together.
        per_panel_w = 9
        # Bigger map row for NMF (requested 2026-05-22). Taller figure +
        # map-favouring ratio so the spatial distribution is easier to read.
        per_comp_row_h = 17
        h_ratios_strip = [3.2, 3.2]
        fig = plt.figure(
            figsize=(per_panel_w * n_cols, per_comp_row_h * n_comp_rows),
            dpi=130,
        )
        # Mirror the PCA branch's slot_specs pattern so every panel has an
        # explicit (map, wordcloud) gridspec pair. The map sub-slot is
        # carved further inside the loop into map/cbar/padding sub-cells,
        # giving every panel the same map width regardless of which one
        # carries the cbar label (only the rightmost panel does).
        gs = fig.add_gridspec(
            2 * n_comp_rows, n_cols,
            height_ratios=h_ratios_strip,
            hspace=0.0, wspace=0.0,
        )
        slot_specs = [(gs[0, j], gs[1, j]) for j in range(n_cols)]
        axes = None

    # Per-method palette: NMF gets its bright per-component hues; PCA's
    # signed diverging cmap is method-wide (set below in the PCA branch).
    palette = METHOD_PALETTES.get(method, COMPONENT_COLORS)
    for i, idx in enumerate(top_idx):
        color = palette[i % len(palette)]

        if method == "pca":
            # 3-row × 48-col subgridspec carves out, within each slot:
            #   - sub-cols [0:31]  → map (31/48 ≈ 65% of slot)
            #   - sub-col [31:32]  → colorbar (1/48 ≈ 2% — half as wide
            #                        as before for a slimmer cbar)
            #   - sub-cols [32:48] → right padding (16/48 ≈ 33%)
            # The right padding holds the cbar's tick labels and axis
            # label; the combined map+cbar+label group ends near outer
            # slot col 3 — which is where each bar chart's right edge
            # sits (bars live at gs[1, 1:3]). That right-aligns the
            # cbar legend with the bar plot below it.
            # Cbar lives at the middle row (height_ratios [1, 2.5, 1])
            # so it's ~55% of the map height, matching the original
            # shrink=0.55 look.
            map_outer_gs, bar_outer_gs = slot_specs[i]
            map_inner = map_outer_gs.subgridspec(
                3, 48, height_ratios=[1, 2.5, 1],
                wspace=0.0, hspace=0.0,
            )
            ax_map = fig.add_subplot(map_inner[:, 0:31])
            ax_cbar = fig.add_subplot(map_inner[1, 31:32])
            ax_bottom = fig.add_subplot(bar_outer_gs)
        else:
            # Same subgridspec layout as PCA, but with a much narrower
            # right gutter (4/48 ≈ 8% vs PCA's 16/48): map gets cols 0:43
            # (~90%), cbar col 43:44 (~2%), padding 44:48 (~8%). The
            # padding holds the rightmost panel's "Component weight"
            # label without making that panel's map
            # any narrower than its neighbours'. Smaller gutter means
            # less empty horizontal space between adjacent components.
            map_outer_gs, bar_outer_gs = slot_specs[i]
            map_inner = map_outer_gs.subgridspec(
                3, 48, height_ratios=[1, 2.5, 1],
                wspace=0.0, hspace=0.0,
            )
            ax_map = fig.add_subplot(map_inner[:, 0:43])
            ax_cbar = fig.add_subplot(map_inner[1, 43:44])
            ax_bottom = fig.add_subplot(bar_outer_gs)
        col = f"comp{i}"

        if method == "pca":
            # Diverging cmap centred at 0. Symmetric vmax so red and blue
            # are scaled to the same magnitude.
            absvals = np.abs(gdf[col].values)
            vmax = float(np.nanquantile(absvals, 0.99))
            if vmax <= 0:
                vmax = float(np.nanmax(absvals)) or 1.0
            cmap_used = _PCA_DIVERGING_CMAP
            map_kwargs = {"vmin": -vmax, "vmax": +vmax}
        else:
            # Single-hue intensity ramp — NMF are non-negative.
            cmap_used = _make_intensity_cmap(color)
            vmax = float(np.nanquantile(gdf[col].values, 0.99))
            if vmax <= 0:
                vmax = float(np.nanmax(gdf[col].values)) or 1.0
            map_kwargs = {"vmin": 0.0, "vmax": vmax}

        cbar_label = {
            "pca": "Component score",
            "nmf": "Component weights",
        }[method]
        # Every panel now uses an explicit `cax` from the subgridspec
        # above (consistent across PCA / NMF). Only the rightmost
        # panel carries the cbar label — the four left panels would
        # repeat the same string and crowd the figure. The colorbar
        # itself still appears on every panel; the caption should define
        # what the color means.
        is_last_panel = (i == len(top_idx) - 1)
        legend_kwds = {"orientation": "vertical",
                       "label": cbar_label if is_last_panel else ""}
        gdf.plot(
            column=col, ax=ax_map, cax=ax_cbar, cmap=cmap_used,
            linewidth=0, legend=True, legend_kwds=legend_kwds,
            missing_kwds={"color": "lightgrey"}, **map_kwargs,
        )
        # Bump colorbar label + tick font sizes (panel titles are at 38pt).
        cbar_ax = ax_cbar if ax_cbar is not None else ax_map.get_figure().axes[-1]
        # NMF use a bigger tick + label font than PCA so the
        # legend matches their larger panel titles (PCA stays at the
        # original sizing because its bar chart sets the visual scale).
        cbar_tick_size = 28 if method == "pca" else 36
        cbar_label_size = 32 if method == "pca" else 48
        cbar_ax.tick_params(labelsize=cbar_tick_size)
        if cbar_ax.get_ylabel():
            # NMF labels sit closer to tick numbers than PCA — bump
            # labelpad so the "Component weights" text doesn't crowd the
            # colorbar.
            label_kwargs = {"fontsize": cbar_label_size}
            if method == "nmf":
                label_kwargs["labelpad"] = 80
            cbar_ax.set_ylabel(cbar_ax.get_ylabel(), **label_kwargs)
        # Title in black, two-line: method/component identifier on top,
        # train-pool correlation with log(income) below.
        method_label = {"pca": "PCA", "nmf": "NMF"}[method]
        if component_correlations is not None and idx in component_correlations:
            r = component_correlations[idx]
            corr_line = f"r = {r:+.3f}"
        else:
            corr_line = "r = n/a"
        # Display index is the panel slot (1..K), not the underlying
        # decomposition index. For NMF the underlying indices are
        # arbitrary (components are exchangeable); for PCA the natural
        # order is preserved, so PC1 is still slot 1.
        # For PCA, the map ax is only the left ~65% of the slot (the
        # cbar + right-padding take the rest). Shift the title rightward
        # in axes coords so it centres over the map+cbar group instead
        # of just the map. NMF keep the default centred title.
        # Title is anchored on ax_map, but ax_map is only the left portion
        # of its slot (cols 0:31 for PCA, 0:39 for NMF out of 48). Shift
        # right so the title sits over the map+cbar+padding centre rather
        # than the map centre — keeps it visually aligned with the
        # full-width wordcloud / bar chart below.
        title_x = 0.7 if method == "pca" else 0.6
        title_size = 38 if method == "pca" else 56
        ax_map.set_title(
            f"{method_label} - Component {i + 1}\n{corr_line}",
            fontsize=title_size, pad=10, color="black", x=title_x,
        )
        ax_map.set_axis_off()
        ax_map.set_aspect("equal")

        # ----- bottom: bar chart for PCA, word cloud for NMF -----
        # ax_bottom was already chosen above based on method.
        loadings = pd.Series(decomp.components_[idx], index=feature_names)

        if method == "pca":
            # Horizontal bar chart sorted by |loading| descending; positive
            # loadings green, negative loadings red. PCA's signed structure
            # is what makes the bar chart informative here.
            ranked = loadings.reindex(loadings.abs().sort_values(ascending=False).index)
            top = ranked.head(TOP_TYPES_PER_COMP)
            labels = [k.replace("_", " ") for k in top.index][::-1]
            values = top.values[::-1]
            bcolors = [BAR_COLOR_POS if v >= 0 else BAR_COLOR_NEG for v in values]
            y_pos = np.arange(len(values))
            ax_bottom.barh(y_pos, values, color=bcolors)
            ax_bottom.set_yticks(y_pos)
            ax_bottom.set_yticklabels(labels, fontsize=28)
            ax_bottom.axvline(0, color="black", linewidth=0.6)
            ax_bottom.tick_params(labelsize=28)
            ax_bottom.grid(True, alpha=0.3, axis="x")
            ax_bottom.set_xlabel("loading", fontsize=32)
        else:
            # NMF: word cloud in the column's hue. Loadings are
            # non-negative by construction so all words are positive.
            top = loadings.nlargest(TOP_TYPES_PER_COMP)
            top = top[top > 0]
            weights = {k.replace("_", " "): float(v) for k, v in top.items()}
            if weights:
                # Square wordcloud — render at 1:1 pixel dimensions and
                # use imshow's default aspect="equal" so the image keeps
                # its square shape (centred in the bottom axis with any
                # extra horizontal space left as margin).
                wc = WordCloud(
                    width=800, height=800, background_color="white",
                    random_state=SEED,
                    color_func=_color_func_for(color),
                ).generate_from_frequencies(weights)
                ax_bottom.imshow(wc, interpolation="bilinear")
            else:
                ax_bottom.text(0.5, 0.5, "(no positive weights)",
                               ha="center", va="center")
            ax_bottom.set_axis_off()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    # JHDC / T&F submission TIFF: combination art (maps + text) at 600 dpi
    # *when printed at the T&F full-page width* (174 mm). This canvas is
    # physically ~22 in wide, so a literal 600-dpi render would be a
    # >13k-px monster; instead we render enough pixels for 600 dpi at page
    # width, then tag the file at 600 dpi so the embedded physical size is
    # correct. LZW-compressed, RGB (production discourages an alpha channel).
    out_tiff = out_path.with_suffix(".tiff")
    PAGE_WIDTH_IN = 174.0 / 25.4          # T&F full-page width
    target_px = PAGE_WIDTH_IN * 600       # pixels needed for 600 dpi at page width
    fig_w_in = float(fig.get_size_inches()[0])
    tiff_dpi = max(150.0, min(600.0, target_px / fig_w_in))
    fig.savefig(out_tiff, dpi=tiff_dpi, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(out_tiff) as im:
        rgb = im.convert("RGB") if im.mode in ("RGBA", "LA", "P") else im
        # Re-tag at 600 dpi so the file reads as 600 dpi at print size.
        rgb.save(out_tiff, compression="tiff_lzw", dpi=(600, 600))
    print(f"  wrote {out_path.name} and {out_tiff.name}")


def plot_component_maps(
    method: str, decomp, Z_all: np.ndarray, top_idx: list[int],
    feats_df: pd.DataFrame, geo: gpd.GeoDataFrame, out_path: Path,
):
    """5-panel grid of choropleths showing each sector's score on a
    selected component."""
    # Build a GeoDataFrame keyed by sector with all 5 component scores
    feats_df = feats_df.copy()
    for i, idx in enumerate(top_idx):
        feats_df[f"comp{i}"] = Z_all[:, idx]
    gdf = geo.merge(feats_df[["key"] + [f"comp{i}" for i in range(len(top_idx))]],
                    on="key", how="left")

    fig, axes = plt.subplots(1, 5, figsize=(22, 5.2), dpi=130)
    for i, (ax, idx) in enumerate(zip(axes, top_idx)):
        col = f"comp{i}"
        # Robust colour bounds: 1st–99th percentile of train values
        vmin = np.nanquantile(gdf[col].values, 0.01)
        vmax = np.nanquantile(gdf[col].values, 0.99)
        gdf.plot(
            column=col, ax=ax, cmap="cividis", linewidth=0,
            vmin=vmin, vmax=vmax, legend=True,
            legend_kwds={"shrink": 0.6, "orientation": "vertical"},
            missing_kwds={"color": "lightgrey"},
        )
        ax.set_title(f"{method.upper()} component {idx}", fontsize=11, pad=6)
        ax.set_axis_off()
        ax.set_aspect("equal")

    fig.suptitle(
        f"{method.upper()} — sector scores on top-{len(top_idx)} components "
        f"(K={K_COMPONENTS})",
        fontsize=14, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path.name}")


# ---------------------------------------------------------------------------
# Plots — descriptions (PCA bar chart, NMF word clouds)
# ---------------------------------------------------------------------------


def plot_pca_descriptions(decomp, feature_names: list[str],
                          top_idx: list[int], out_path: Path):
    """5-panel bar chart of each component's top positive + negative loadings."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 7), dpi=130)
    for ax, idx in zip(axes, top_idx):
        loadings = pd.Series(decomp.components_[idx], index=feature_names)
        # Pick top-N positive and top-N negative
        n_each = TOP_TYPES_PER_COMP // 2
        top_pos = loadings.nlargest(n_each)
        top_neg = loadings.nsmallest(n_each)[::-1]
        combined = pd.concat([top_neg, top_pos])
        colors = ["#d62728"] * n_each + ["#1f77b4"] * n_each

        y_pos = np.arange(len(combined))
        ax.barh(y_pos, combined.values, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(combined.index, fontsize=8)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(f"PCA comp {idx}\nexplained-var: "
                     f"{decomp.explained_variance_ratio_[idx] * 100:.1f}%",
                     fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "PCA top-5 components — top positive (blue) and negative (red) loadings",
        fontsize=14, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path.name}")


def _wordcloud_one(weights: dict[str, float], title: str, ax) -> None:
    if len(weights) == 0:
        ax.text(0.5, 0.5, "(no weights)", ha="center")
    else:
        wc = WordCloud(
            width=600, height=400, background_color="white",
            colormap="cividis", relative_scaling=0.6,
            random_state=SEED,
        ).generate_from_frequencies(weights)
        ax.imshow(wc, interpolation="bilinear")
    ax.set_title(title, fontsize=10, pad=6)
    ax.set_axis_off()


def plot_wordcloud_descriptions(
    method: str, decomp, feature_names: list[str], top_idx: list[int],
    out_path: Path,
):
    """5-panel grid of word clouds — one per component."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.5), dpi=130)
    for ax, idx in zip(axes, top_idx):
        loadings = pd.Series(decomp.components_[idx], index=feature_names)
        # Take top-N positive loadings; word-cloud expects positive weights
        top = loadings.nlargest(TOP_TYPES_PER_COMP)
        top = top[top > 0]
        weights = {k.replace("_", " "): float(v) for k, v in top.items()}
        _wordcloud_one(weights, f"{method.upper()} component {idx}", ax)

    fig.suptitle(
        f"{method.upper()} top-5 components — top {TOP_TYPES_PER_COMP} "
        f"contributing POI types per component (size ∝ loading)",
        fontsize=14, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(only_method: str | None = None,
         splits: list[str] | None = None) -> int:
    FIGURES_STAGE04_DIR.mkdir(parents=True, exist_ok=True)

    if splits is None:
        splits = DEFAULT_SPLITS

    for split in splits:
        print(f"\n{'=' * 60}\nSplit: {split}\n{'=' * 60}")
        print(f"Loading data (split {split} train pool)...")
        feats_df, feature_cols, pool_keys, held_out_keys, geo = load_train_data(split)
        train_mask = feats_df["key"].isin(pool_keys).values
        print(f"  feats: {len(feats_df):,} sectors × {len(feature_cols)} types")
        print(f"  train pool: {int(train_mask.sum()):,} sectors")

        # Per-sector log income (for correlation reporting). Computed on train
        # pool only — so the correlations reported under each panel reflect
        # train-fold relationships, not held-out structure.
        income = pd.read_csv(CENSUS_CSV, dtype={"CD_SETOR": str},
                             usecols=["CD_SETOR", "code_muni", "income_pc"])
        income = income[income.code_muni == CENSUS_MUNI_CODE].copy()
        income["key"] = normalize_cd_setor(income["CD_SETOR"])
        income["log_income"] = np.log(income["income_pc"])
        feats_df = feats_df.merge(income[["key", "log_income"]], on="key", how="left")
        log_income_train = feats_df.loc[train_mask, "log_income"].values

        X_raw_all = feats_df[feature_cols].values.astype(np.int64)
        X_log_all = np.log1p(X_raw_all.astype(np.float64))
        X_log_train = X_log_all[train_mask]
        X_raw_train = X_raw_all[train_mask]

        methods = [only_method] if only_method else ["pca", "nmf"]
        print(f"\nFitting on train pool at K = {K_COMPONENTS}, methods: {methods}")
        for method in methods:
            decomp = fit_one_method(method, X_log_train, X_raw_train, k=K_COMPONENTS)
            print(f"\n[{method}]")
            Z_all = transform_all(method, decomp, X_log_all, X_raw_all)
            top_idx = top_5_components(method, decomp, Z_all)
            print(f"  top-5 component indices (pre-reorder): {top_idx}")

            # Pearson r between each component and log(income) on the train pool.
            Z_train = Z_all[train_mask]
            component_correlations = {}
            for c in range(Z_train.shape[1]):
                r = float(np.corrcoef(Z_train[:, c], log_income_train)[0, 1])
                component_correlations[c] = r

            # For NMF, reorder the displayed components by absolute
            # Pearson correlation with log(income), descending. PCA keeps
            # its natural variance-explained order. The reordering is
            # purely cosmetic (which left-to-right slot each component
            # lands in) — the underlying fit is untouched. Requested
            # 2026-05-21 for fig:decomp_results so the most
            # income-informative component of each method reads first.
            if method == "nmf":
                top_idx = sorted(
                    top_idx,
                    key=lambda c: abs(component_correlations[c]),
                    reverse=True,
                )
            print(f"  top-5 component indices: {top_idx}")
            for c in top_idx:
                print(f"  comp {c}: r = {component_correlations[c]:+.3f}")

            out_path = (FIGURES_STAGE04_DIR /
                        f"stage04_components_combined_{method}.png")
            plot_combined_components(
                method, decomp, Z_all, top_idx, feats_df, geo, feature_cols,
                held_out_keys, out_path,
                component_correlations=component_correlations,
            )

    return 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--method", default=None, choices=["pca", "nmf"],
                   help="Render only one method (faster).")
    p.add_argument("--split", default=None,
                   choices=["holdout"],
                   help="Split to render (holdout, the stripe-based "
                        "spatial-validation split used in the paper). "
                        "Combine with --method to render a single figure.")
    args = p.parse_args()
    splits = [args.split] if args.split else None
    sys.exit(main(only_method=args.method, splits=splits))
