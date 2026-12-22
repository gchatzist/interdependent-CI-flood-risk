from __future__ import annotations
import os
import csv
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.crs import CRS
import matplotlib.pyplot as plt

Curve = Dict[str, Any]
Library = Dict[str, Curve]

DAMAGE_FIELDS = ("dmg_mean", "dmg_max", "dmg_mean1", "dmg_max1")


# ===================================================
# --- 1. Depth-damage curve (DFC) functions ---
# ===================================================

def read_dfc_curve(path):
    """
    Reads a DFC .tsv file with format:
        # comments
        DF <id> <unit> <description>
        <depth> <damage>

    Returns:
    dfc_dict: Dictionary with DFC information
    {<curve_id>: {"unit": "PER_ASSET"|"PER_SQM", "depth": np.ndarray, "damage": np.ndarray, "desc": str}}
    """
    path = Path(path)
    dfc_dict = {}

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        current_id = None
        current_unit = None
        current_desc = ""
        depths = []
        damages = []

        for r in reader:
            # strip whitespace from each cell
            r = [c.strip() for c in r]
            # skip blank rows and comments
            if not r or all(c == "" for c in r) or r[0].startswith("#"):
                continue
            # DF header: flush previous curve and start a new one
            if r[0].upper() == "DF":
                # flush the previous curve before starting a new one
                if current_id is not None:
                    if len(depths) < 2:
                        raise ValueError(f"Curve {current_id} has fewer than 2 points")
                    d = np.asarray(depths, dtype=float)
                    v = np.asarray(damages, dtype=float)
                    order = np.argsort(d, kind="mergesort")
                    d, v = d[order], v[order]
                    # keep the last of any duplicate depths
                    keep = np.ones_like(d, dtype=bool)
                    keep[:-1] = d[:-1] != d[1:]
                    d, v = d[keep], v[keep]
                    if d.size < 2:
                        raise ValueError(f"Curve {current_id} collapsed to <2 unique depths after dedup")
                    dfc_dict[current_id] = {"unit": current_unit, "depth": d, "damage": v, "desc": current_desc}
                # parse new header
                if len(r) < 3:
                    raise ValueError(f"DF header must be: DF <id> <unit> [<desc...>]; got {r}")
                current_id = r[1]
                current_unit = r[2].upper()
                if current_unit not in ("PER_ASSET", "PER_SQM"):
                    raise ValueError(f"Invalid unit '{current_unit}' in curve {current_id}")
                current_desc = " ".join(r[3:]).strip() if len(r) > 3 else ""
                depths = []
                damages = []
                continue
            # data row
            if current_id is None:
                raise ValueError(f"Data row before any DF header: {r}")
            if len(r) < 2:
                raise ValueError(f"Malformed data row in curve {current_id}: {r}")
            try:
                d = float(r[0])
                v = float(r[1])
            except ValueError:
                raise ValueError(f"Non-numeric depth/damage in curve {current_id}: {r}")
            depths.append(d)
            damages.append(v)

        # flush the last curve
        if current_id is not None:
            if len(depths) < 2:
                raise ValueError(f"Curve {current_id} has fewer than 2 points")
            d = np.asarray(depths, dtype=float)
            v = np.asarray(damages, dtype=float)
            order = np.argsort(d, kind="mergesort")
            d, v = d[order], v[order]
            keep = np.ones_like(d, dtype=bool)
            keep[:-1] = d[:-1] != d[1:]
            d, v = d[keep], v[keep]
            if d.size < 2:
                raise ValueError(f"Curve {current_id} collapsed to <2 unique depths after dedup")
            dfc_dict[current_id] = {"unit": current_unit, "depth": d, "damage": v, "desc": current_desc}

    if not dfc_dict:
        raise ValueError(f"No DF blocks found in {path}")
    return dfc_dict


# Helper functions

def plot_dfc_curves(dfc_dict, *, show=True, save_dir=None, dpi=140):
    """
    Plot all curves, one figure per unit type (PER_ASSET / PER_SQM).
    """
    per_asset = {k: v for k, v in dfc_dict.items() if v.get("unit") == "PER_ASSET"}
    per_sqm = {k: v for k, v in dfc_dict.items() if v.get("unit") == "PER_SQM"}

    def _make_plot(curves, title, ylabel):
        if not curves:
            return None
        fig, ax = plt.subplots()
        for cid, c in sorted(curves.items(), key=lambda x: x[0]):
            label = f"{cid}" + (f" — {c.get('desc', '')}" if c.get("desc") else "")
            ax.plot(c["depth"], c["damage"], label=label)
        ax.set_title(title)
        ax.set_xlabel("Depth (m)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", linewidth=0.5, alpha=0.4)
        if len(curves) > 8:
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
            fig.tight_layout(rect=[0, 0, 0.8, 1])
        else:
            ax.legend(frameon=False)
            fig.tight_layout()
        return fig

    fig_asset = _make_plot(per_asset, "Depth-Damage Curves (PER_ASSET)", "Damage per asset (currency)")
    fig_sqm = _make_plot(per_sqm, "Depth-Damage Curves (PER_SQM)", "Damage per m2 (currency/m2)")

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        if fig_asset is not None:
            fig_asset.savefig(save_dir / "dfc_per_asset.png", dpi=dpi, bbox_inches="tight")
        if fig_sqm is not None:
            fig_sqm.savefig(save_dir / "dfc_per_sqm.png", dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()


def norm_curve_id(val):
    """
    Normalize mcmcode values to match DFC keys (i.e. return a str) ('' if missing, 1.0 -> '1').
    """
    if val is None:
        return ""
    if isinstance(val, (np.floating, float)):
        if np.isnan(val):
            return ""
        return str(int(val)) if float(val).is_integer() else str(val)
    if isinstance(val, (np.integer, int)):
        return str(int(val))
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return ""
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
        return s
    except Exception:
        return s


def safe_for_gpkg(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    GeoPackage reserves 'fid' as its integer primary key. Rename any existing
    attribute column called 'fid' (any case) to '<name>_orig' so writing works.
    """
    fid_like = [c for c in gdf.columns if c.lower() == "fid" and c != gdf.geometry.name]
    if fid_like:
        gdf = gdf.rename(columns={c: f"{c}_orig" for c in fid_like})
    return gdf


# ===================================================
# --- 2. Damages estimation ---
# ===================================================

def fast_zonal_stats(polygons, raster_path, events_crs, min_depth=0.01, all_touched=True, mean_over="wet"):
    """
    Compute per-polygon depth statistics by rasterizing all polygons once onto the raster grid,
    then aggregating with numpy.

    Adds columns: depth_mean, depth_max, wet_area (m2), n_cells.

    param:
    polygons : GeoDataFrame or path, containing features (e.g. buildings).
    raster_path : flood depth raster (nodata/NaN treated as dry = 0).
    events_crs : CRS to use if none in raster
    min_depth : cells with depth >= min_depth count as wet (for wet_area and for the 'wet' mean).
    all_touched : rasterize every cell touched by a polygon (recommended for
                  building footprints smaller than / comparable to cell size;
                  all_touched=False replicates QGIS default 'cell centre in
                  polygon' behaviour).
    mean_over : 'wet' -> depth_mean over wet cells only (pairs naturally with
                wet_area for PER_SQM damages);
                'all' -> mean over every cell in the footprint (QGIS zonal
                statistics default; dry cells drag the mean down).

    Notes / assumptions:
    - Each raster cell is assigned to at most ONE polygon (later polygons in
      the GeoDataFrame overwrite earlier ones where footprints overlap).
    - Polygons that rasterize to zero cells (tiny slivers with
      all_touched=False, or outside the raster) get depth_mean = depth_max =
      wet_area = 0 and n_cells = 0.
    - Row order of the output matches the input (needed for per-building EAD).
    """
    if mean_over not in ("wet", "all"):
        raise ValueError("mean_over must be 'wet' or 'all'")

    gdf = gpd.read_file(polygons) if isinstance(polygons, (str, Path)) else polygons.copy()

    with rasterio.open(raster_path) as src:
        src_crs = src.crs if src.crs is not None else events_crs
        if gdf.crs != src_crs:
            gdf = gdf.to_crs(src_crs)
        depth = src.read(1).astype(np.float64)
        if src.nodata is not None:
            depth[depth == src.nodata] = 0.0
        transform = src.transform
        cell_area = abs(transform.a * transform.e)

    depth = np.nan_to_num(depth, nan=0.0)
    depth[depth < 0] = 0.0

    # rasterize: polygon i gets id i+1 (0 = background)
    shapes = ((geom, i + 1) for i, geom in enumerate(gdf.geometry))
    zones = features.rasterize(
        shapes, out_shape=depth.shape, transform=transform,
        fill=0, dtype="int32", all_touched=all_touched,
    )

    zid = zones.ravel()
    dep = depth.ravel()
    inside = zid > 0
    zid = zid[inside]
    dep = dep[inside]

    n = len(gdf)
    n_cells = np.bincount(zid, minlength=n + 1)[1:]

    wet = dep >= min_depth
    zid_wet = zid[wet]
    dep_wet = dep[wet]
    wet_cells = np.bincount(zid_wet, minlength=n + 1)[1:]

    if mean_over == "wet":
        sums = np.bincount(zid_wet, weights=dep_wet, minlength=n + 1)[1:]
        counts = wet_cells
    else:
        sums = np.bincount(zid, weights=dep, minlength=n + 1)[1:]
        counts = n_cells

    with np.errstate(invalid="ignore", divide="ignore"):
        depth_mean = np.where(counts > 0, sums / counts, 0.0)

    depth_max = np.zeros(n + 1, dtype=np.float64)
    np.maximum.at(depth_max, zid, dep)
    depth_max = depth_max[1:]

    gdf["depth_mean"] = depth_mean
    gdf["depth_max"] = depth_max
    gdf["wet_area"] = wet_cells * cell_area
    gdf["n_cells"] = n_cells

    n_empty = int((n_cells == 0).sum())
    if n_empty:
        warnings.warn(f"{n_empty}/{n} polygons rasterized to zero cells "
                      "(tiny footprints or outside raster). Their stats are 0. "
                      "Consider all_touched=True or check extents.")
    return gdf


# ===================================================
# --- 3. Damage computation ---
# ===================================================

def determine_damage(dfc_lib: Library, curve_id: str,
                     depth: float | np.ndarray, *,
                     area_sqm: float | np.ndarray | None = None):
    """
    Interpolate monetary damage for depth(s) on one curve. np.interp clamps
    outside the curve domain to the end-point damages. PER_SQM curves require
    area_sqm (scalar or array aligned with depth).
    """
    if curve_id not in dfc_lib:
        raise KeyError(f"Curve '{curve_id}' not found")
    curve = dfc_lib[curve_id]
    dmg = np.interp(depth, curve["depth"], curve["damage"])
    if curve["unit"] == "PER_SQM":
        if area_sqm is None:
            raise ValueError(f"Curve '{curve_id}' is PER_SQM; area_sqm is required")
        dmg = dmg * np.asarray(area_sqm, dtype=float)
    return dmg


def compute_damages(gdf: gpd.GeoDataFrame, dfc_lib: Library,
                    code_fields=("mcmcode", "mcmcode1"),
                    area_field: str = "wet_area",
                    damage_depth_threshold: float = 0.10) -> gpd.GeoDataFrame:
    """
    Vectorized damage computation. For each code field and each of
    depth_mean/depth_max, adds a damage column:

        mcmcode  -> dmg_mean,  dmg_max
        mcmcode1 -> dmg_mean1, dmg_max1

    damage_depth_threshold : depths (m) below this give 0 damage, whatever
                             the curve says. Applied to the depth that drives
                             each column (depth_mean for dmg_mean*, depth_max
                             for dmg_max*). Set to 0 to disable.

    Rows with missing/unknown curve id or NaN depth get NaN damage.
    Instead of a per-row apply, rows are grouped by curve id and each group
    is interpolated in one np.interp call.
    """
    for f in list(code_fields) + ["depth_mean", "depth_max", area_field]:
        if f not in gdf.columns:
            raise ValueError(f"Missing required field: '{f}'")

    gdf = gdf.copy()
    area = pd.to_numeric(gdf[area_field], errors="coerce").to_numpy(dtype=float)

    for ci, code_field in enumerate(code_fields):
        suffix = "" if ci == 0 else str(ci)
        codes = gdf[code_field].map(norm_curve_id).to_numpy(dtype=object)

        for depth_field, out_field in (("depth_mean", f"dmg_mean{suffix}"),
                                       ("depth_max", f"dmg_max{suffix}")):
            depths = pd.to_numeric(gdf[depth_field], errors="coerce").to_numpy(dtype=float)
            out = np.full(len(gdf), np.nan)

            for code in pd.unique(codes):
                if code == "" or code not in dfc_lib:
                    if code != "":
                        warnings.warn(f"Curve id '{code}' in field '{code_field}' "
                                      "not found in DFC library; damages set to NaN.")
                    continue
                m = (codes == code) & np.isfinite(depths)
                if not m.any():
                    continue
                curve = dfc_lib[code]
                vals = np.interp(depths[m], curve["depth"], curve["damage"])
                # cut-off: no damage below the threshold depth
                vals[depths[m] < damage_depth_threshold] = 0.0
                if curve["unit"] == "PER_SQM":
                    vals = vals * area[m]
                out[m] = vals

            gdf[out_field] = out
    return gdf


def write_damage_report(damage_layer: str | Path | gpd.GeoDataFrame,
                        output_txt: str | Path,
                        wet_area_threshold: float | None = None) -> dict:
    """
    Totals of dmg_mean/dmg_max/dmg_mean1/dmg_max1 (NaNs ignored), optionally
    counting only assets with wet_area >= wet_area_threshold. Writes a .txt
    and returns the totals dict.
    """
    gdf = gpd.read_file(damage_layer) if isinstance(damage_layer, (str, Path)) else damage_layer
    output_txt = Path(output_txt)

    required = list(DAMAGE_FIELDS)
    missing = [c for c in required if c not in gdf.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    if wet_area_threshold is not None:
        gdf = gdf[pd.to_numeric(gdf["wet_area"], errors="coerce") >= wet_area_threshold]
    if len(gdf) == 0:
        raise ValueError("No features left after wet_area filtering")

    totals = {f: float(np.nansum(pd.to_numeric(gdf[f], errors="coerce"))) for f in required}

    name = damage_layer if isinstance(damage_layer, (str, Path)) else "GeoDataFrame"
    text = (f'Total damages for "{name}"\n'
            f"Damage with mean depth : {totals['dmg_mean']:,.2f}\n"
            f"Damage with max depth: {totals['dmg_max']:,.2f}\n"
            f"Damage with mean depth and mcmcode1: {totals['dmg_mean1']:,.2f}\n"
            f"Damage with max depth and mcmcode1: {totals['dmg_max1']:,.2f}\n")
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text(text, encoding="utf-8")
    print(f"Damage summary written to: {output_txt}")
    return totals


# ===================================================
# --- 4. Expected Annual Damage (EAD) ---
# ===================================================

def calculate_ead(dmgs: list, negligible_tol=None, max_potential_dmg=None) -> float:
    """
    Trapezoidal integration of EAD over exceedance probability F = 1/RP
    (Mays, Water Resources Engineering, 2nd ed., p.597).

    dmgs : list of (RP, Damage) pairs, RP >= 1.
    negligible_tol : damages <= this are treated as 0.
    max_potential_dmg : damage assigned to the F = 0 (infinite RP) event.

    Tails (Flood Modeller convention,
    https://help.floodmodeller.com/docs/damage-calculator-present-value-damages-pvd):
    - Low probability: if no F=0 point, linear extrapolation from the two
      rarest events to F = 0.
    - High probability: if the most frequent event still has damage > 0,
      linear extrapolation to damage = 0 (F capped at 1).
    """
    pts = []
    seen_rps = {}
    for rp, dmg in dmgs:
        if rp in seen_rps:
            warnings.warn(f"Duplicate return period (RP={rp}); keeping first value "
                          f"({seen_rps[rp]}), ignoring ({dmg}).", RuntimeWarning)
            continue
        if rp >= 1 and dmg >= 0 and math.isfinite(rp) and math.isfinite(dmg):
            pts.append((1.0 / rp, float(dmg)))
            seen_rps[rp] = dmg
        else:
            warnings.warn(f"Skipping invalid data point: RP={rp}, Damage={dmg}", RuntimeWarning)
    if len(pts) < 2:
        raise ValueError("Need at least two valid (RP, Damage) pairs to integrate EAD.")

    if max_potential_dmg is not None:
        pts.append((0.0, float(max_potential_dmg)))

    pts.sort(key=lambda t: t[0])

    if negligible_tol is not None:
        pts = [(f, 0.0 if d <= negligible_tol else d) for f, d in pts]

    for i in range(len(pts) - 1):
        if pts[i + 1][1] > pts[i][1]:
            warnings.warn(f"Non-monotonic damages between {pts[i]} and {pts[i + 1]}: "
                          "damages should not increase with exceedance probability.",
                          RuntimeWarning)

    # core trapezoidal integration
    ead = 0.0
    for (f1, d1), (f2, d2) in zip(pts[:-1], pts[1:]):
        ead += 0.5 * (d1 + d2) * (f2 - f1)

    # low-probability tail: extrapolate to F = 0
    if pts[0][0] > 0 and pts[0][1] > 0:
        f1, d1 = pts[0]
        f2, d2 = pts[1]
        slope = (d1 - d2) / (f1 - f2)
        if slope > 0:
            raise ValueError("Damage not increasing towards rarer events; "
                             "check the rare-event inputs.")
        d_at_0 = d1 - slope * f1
        ead += 0.5 * (d1 + d_at_0) * f1

    # high-probability tail: extrapolate to damage = 0
    if pts[-1][1] > 0:
        warnings.warn(f"No zero-damage event provided; extrapolating from "
                      f"{pts[-2]}, {pts[-1]}.", RuntimeWarning)
        f1, d1 = pts[-2]
        f2, d2 = pts[-1]
        if d1 <= d2:
            warnings.warn("Damages not decreasing between the two most frequent "
                          "events; using F=1, damage=0.", RuntimeWarning)
            f_at_0 = 1.0
        else:
            f_at_0 = min(1.0, f2 - d2 * ((f2 - f1) / (d2 - d1)))
        ead += 0.5 * (f_at_0 - f2) * d2

    return ead


def calculate_ead_per_asset(rps, dmg_matrix) -> tuple[np.ndarray, int]:
    """
    Vectorized EAD for many assets at once, using the SAME integration and
    tail rules as calculate_ead (trapezoid over F = 1/RP, linear
    extrapolation to F = 0 for the rare tail, linear extrapolation to
    damage = 0 for the frequent tail, F capped at 1).

    rps : 1D array-like of return periods, length m (unique, >= 1).
    dmg_matrix : (n_assets, m) damages; column j belongs to rps[j].
                 NaN is treated as 0 damage; rows that are NaN for every
                 event get EAD = NaN (e.g. unknown curve id).

    Differences from calculate_ead (needed because it runs per building,
    where odd damage patterns are common and must not stop the run):
    - Where an asset's damage DEcreases towards the rarest event (which makes
      calculate_ead raise), the rare tail is extrapolated flat instead
      (damage at F = 0 = damage at the rarest event).
    - negligible_tol / max_potential_dmg are not applied (they are
      totals-level settings).

    returns: (ead array of length n_assets, number of assets where the flat
              rare tail was used)
    """
    rps = np.asarray(rps, dtype=float)
    D = np.asarray(dmg_matrix, dtype=float)
    if D.ndim != 2 or D.shape[1] != rps.size:
        raise ValueError("dmg_matrix must be (n_assets, len(rps))")
    if rps.size < 2:
        raise ValueError("Need at least two return periods.")
    if np.unique(rps).size != rps.size or np.any(rps < 1):
        raise ValueError("Return periods must be unique and >= 1.")

    all_nan = np.all(~np.isfinite(D), axis=1)
    D = np.clip(np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    # sort columns by exceedance probability F ascending (rarest event first)
    F = 1.0 / rps
    order = np.argsort(F)
    F = F[order]
    D = D[:, order]

    # core trapezoidal integration
    ead = np.sum(0.5 * (D[:, :-1] + D[:, 1:]) * np.diff(F), axis=1)

    # low-probability tail: extrapolate from the two rarest events to F = 0
    f1, f2 = F[0], F[1]
    d1, d2 = D[:, 0], D[:, 1]
    slope = (d1 - d2) / (f1 - f2)
    n_flat = int(np.sum((slope > 0) & (d1 > 0)))
    slope = np.minimum(slope, 0.0)
    d_at_0 = d1 - slope * f1
    ead += np.where(d1 > 0, 0.5 * (d1 + d_at_0) * f1, 0.0)

    # high-probability tail: extrapolate from the two most frequent events to damage = 0
    fa, fb = F[-2], F[-1]
    da, db = D[:, -2], D[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_at_0 = np.where(da > db, fb - db * ((fb - fa) / (db - da)), 1.0)
    f_at_0 = np.clip(f_at_0, fb, 1.0)
    ead += np.where(db > 0, 0.5 * (f_at_0 - fb) * db, 0.0)

    ead[all_nan] = np.nan
    return ead, n_flat


def plot_dmg_probability_curve(dmgs: list, negligible_tol=None, max_potential_dmg=None,
                               show=True, save_path=None):
    """
    Damage vs exceedance probability: user input (blue) and the processed +
    extrapolated curve actually integrated by calculate_ead (black).
    """
    pts = []
    seen = set()
    for rp, dmg in dmgs:
        if rp in seen:
            continue
        if rp >= 1 and dmg >= 0 and math.isfinite(rp) and math.isfinite(dmg):
            pts.append((1.0 / rp, float(dmg)))
            seen.add(rp)
    if len(pts) < 2:
        raise ValueError("Need at least two valid (RP, Damage) pairs.")
    if max_potential_dmg is not None:
        pts.append((0.0, float(max_potential_dmg)))
    pts.sort(key=lambda t: t[0])
    if negligible_tol is not None:
        pts = [(f, 0.0 if d <= negligible_tol else d) for f, d in pts]

    if pts[0][0] > 0 and pts[0][1] > 0:
        f1, d1 = pts[0]
        f2, d2 = pts[1]
        slope = (d1 - d2) / (f1 - f2)
        if slope > 0:
            raise ValueError("Damage not increasing towards rarer events.")
        pts.append((0.0, d1 - slope * f1))
        pts.sort(key=lambda t: t[0])

    if pts[-1][1] > 0:
        f1, d1 = pts[-2]
        f2, d2 = pts[-1]
        f_at_0 = 1.0 if d1 <= d2 else min(1.0, f2 - d2 * ((f2 - f1) / (d2 - d1)))
        pts.append((f_at_0, 0.0))
        pts.sort(key=lambda t: t[0])

    plt.figure(figsize=(7, 5))
    plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-k",
             label="Processed + extrapolated")
    plt.plot([1.0 / rp for rp, _ in dmgs if rp > 0], [d for _, d in dmgs], "ob",
             label="User input (F=1/RP)")
    plt.xlabel("Exceedance probability F = 1/RP")
    plt.ylabel("Damage")
    plt.title("Damage-exceedance probability curve")
    plt.grid(True, which="both", ls=":")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140, bbox_inches="tight")
    if show:
        plt.show()


# ===================================================
# --- 5. Event set -> EAD pipeline ---
# ===================================================

def run_ead_analysis(exposure_path: str | Path,
                     dfc_file: str | Path,
                     event_rasters: Dict[float, str | Path],
                     out_dir: str | Path,
                     damage_field: str = "dmg_mean",
                     wet_area_threshold: float | None = None,
                     min_depth: float = 0.01,
                     all_touched: bool = True,
                     mean_over: str = "all",
                     negligible_tol: float | None = None,
                     max_potential_dmg: float | None = None,
                     save_per_event: bool = True,
                     events_crs: CRS | str | int | None = None,
                     save_per_building_ead: bool = True,
                     damage_depth_threshold: float = 0.10):
    """
    Full chain: for each event raster, compute zonal stats + damages, total
    the chosen damage_field, then integrate EAD across return periods.
    Optionally also integrates EAD per building and writes it to a GeoPackage.

    param:
    exposure_path : buildings layer with mcmcode / mcmcode1 fields.
    dfc_file : DFC .tsv depth-damage curve file.
    event_rasters : dict {return_period: raster_path},
                    e.g. {2: 'synth_T0002.tif', ..., 1000: 'synth_T1000.tif'}.
    out_dir : output directory (per-event .gpkg + summary csv written here).
    damage_field : which damage column to total for the EAD curve
                   ('dmg_mean', 'dmg_max', 'dmg_mean1', 'dmg_max1').
    wet_area_threshold : if set, only assets with wet_area >= threshold count
                         towards each event total (mirrors the old report filter).
                         The same filter is applied per building before the
                         per-building EAD (damage = 0 for that event).
    min_depth / all_touched / mean_over : passed to fast_zonal_stats.
                 mean_over defaults to 'all': the mean over the whole footprint
                 can only grow as events get bigger, so a building's damage
                 never switches off in a larger event. With 'wet', shallow
                 cells joining the average in bigger events can pull the mean
                 below damage_depth_threshold (damage in T5 but not T10).
    negligible_tol / max_potential_dmg : passed to calculate_ead (totals only).
    save_per_event : write buildings_damage_T<RP>.gpkg per event.
    events_crs : CRS to assume for event rasters without an embedded CRS (.asc).
    save_per_building_ead : write buildings_ead.gpkg with, per building:
                            ead_dmg_mean, ead_dmg_max, ead_dmg_mean1, ead_dmg_max1
                            and the <damage_field>_T<RP> damage of every event.
    damage_depth_threshold : depth (m) below which damage is 0 (passed to
                             compute_damages). Default 0.10 = 10 cm.

    returns:
    ead : float (total EAD for damage_field)
    table : pd.DataFrame with per-event totals (all four damage fields).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dfc_lib = read_dfc_curve(dfc_file)
    exposure = gpd.read_file(exposure_path)
    n_assets = len(exposure)

    rps_sorted = sorted(event_rasters)
    # per-building damages per event: {field: (n_assets, n_events)}
    dmg_store = {f: np.full((n_assets, len(rps_sorted)), np.nan) for f in DAMAGE_FIELDS}

    records = []
    for j, rp in enumerate(rps_sorted):
        raster = event_rasters[rp]
        print(f"--- Event T={rp} yr : {raster}")
        g = fast_zonal_stats(exposure, raster, events_crs, min_depth=min_depth,
                             all_touched=all_touched, mean_over=mean_over)
        g = compute_damages(g, dfc_lib, damage_depth_threshold=damage_depth_threshold)

        if save_per_event:
            safe_for_gpkg(g).to_file(out_dir / f"buildings_damage_T{int(rp):04d}.gpkg", driver="GPKG")

        wet_area = pd.to_numeric(g["wet_area"], errors="coerce").to_numpy(dtype=float)
        if wet_area_threshold is None:
            counts = np.ones(n_assets, dtype=bool)
        else:
            counts = wet_area >= wet_area_threshold

        rec = {"return_period": rp}
        for f in DAMAGE_FIELDS:
            vals = pd.to_numeric(g[f], errors="coerce").to_numpy(dtype=float)
            # same filter as the event totals: excluded buildings contribute 0
            vals_f = np.where(counts, vals, np.where(np.isnan(vals), np.nan, 0.0))
            dmg_store[f][:, j] = vals_f
            rec[f] = float(np.nansum(vals_f))
        rec["n_wet_buildings"] = int((wet_area > 0).sum())
        records.append(rec)
        print(f"    total {damage_field} = {rec[damage_field]:,.0f} | "
              f"wet buildings = {rec['n_wet_buildings']}")

    table = pd.DataFrame(records).sort_values("return_period").reset_index(drop=True)
    table.to_csv(out_dir / "event_damage_summary.csv", index=False)

    dmgs = list(zip(table["return_period"], table[damage_field]))
    ead = calculate_ead(dmgs, negligible_tol=negligible_tol,
                        max_potential_dmg=max_potential_dmg)

    # --- per-building EAD ---
    if save_per_building_ead:
        ead_gdf = exposure.copy()
        for f in DAMAGE_FIELDS:
            ead_b, n_flat = calculate_ead_per_asset(rps_sorted, dmg_store[f])
            ead_gdf[f"ead_{f}"] = ead_b
            if n_flat:
                print(f"    [{f}] {n_flat} buildings have lower damage at the rarest "
                      f"event than the next one; flat rare-event tail used for them.")
        # damages of the chosen field per event, handy for mapping/checking
        for j, rp in enumerate(rps_sorted):
            ead_gdf[f"{damage_field}_T{int(rp):04d}"] = dmg_store[damage_field][:, j]

        ead_path = out_dir / "buildings_ead.gpkg"
        safe_for_gpkg(ead_gdf).to_file(ead_path, driver="GPKG")

        sum_b = float(np.nansum(ead_gdf[f"ead_{damage_field}"]))
        n_pos = int((ead_gdf[f"ead_{damage_field}"] > 0).sum())
        print(f"\nPer-building EAD written to: {ead_path}")
        print(f"    buildings with EAD > 0: {n_pos}/{n_assets}")
        print(f"    sum of per-building EAD ({damage_field}) = {sum_b:,.2f} "
              f"(total-curve EAD = {ead:,.2f})")

    (out_dir / "ead_result.txt").write_text(
        f"EAD ({damage_field}) = {ead:,.2f}\n"
        f"Events: {dmgs}\n"
        f"negligible_tol={negligible_tol}, max_potential_dmg={max_potential_dmg}\n",
        encoding="utf-8")
    print(f"\nEAD ({damage_field}) = {ead:,.2f}")
    print(f"Outputs in: {out_dir}")

    return ead, table


# ===================================================
# --- Example usage ---
# ===================================================
if __name__ == "__main__":
    exposure = "data/building_data.shp"
    dfc = "data/DFC_no warning.tsv"
    return_periods = [5, 10, 20, 30, 50, 100, 150, 200, 500, 1000]
    events = {rp: f"data/hazard/flood_depth_T{rp:04d}.asc" for rp in return_periods}
    events_CRS = CRS.from_epsg(27700)

    ead, table = run_ead_analysis(
        exposure, dfc, events,
        out_dir="results/ead",
        damage_field="dmg_mean",
        wet_area_threshold=2,  # m2, ignore buildings with less wet area
        negligible_tol=None,
        max_potential_dmg=None,
        events_crs=events_CRS,
        save_per_building_ead=True,
        damage_depth_threshold=0.10,  # no damage below 10 cm
        mean_over="all",  # footprint mean; keeps damage monotonic across events
    )
    print(table)

    # damage-probability curve of the integrated field
    dmgs = list(zip(table["return_period"], table["dmg_mean"]))
    plot_dmg_probability_curve(dmgs)
