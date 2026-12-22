import os
import sys
import importlib.util
from pathlib import Path
import geopandas as gpd
import numpy as np
import osmnx as ox

# ===================================================
# --- 1. Import the network-analysis building blocks
# ===================================================

_THIS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("networks_analysis", _THIS_DIR / "1_networks_analysis.py")
na = importlib.util.module_from_spec(_spec)
sys.modules["networks_analysis"] = na
_spec.loader.exec_module(na)


# ===================================================
# --- 2. Expected annual service disruption ---
# ===================================================

def people_affected(polygons, availability_field, pop_field="pop_bld_in"):
    """
    Number of people without a service, per building.

    param:
    polygons: gdf, building polygons with availability_field and pop_field
    (i.e. one event's output of run_disruption_analysis).
    availability_field : column name, 1 = service available, 0 = lost.
    pop_field : population-per-building column.

    returns:
    naff : np.ndarray, people without the service, aligned with polygons rows.
    """
    pop = np.nan_to_num(polygons[pop_field].to_numpy(dtype=float), nan=0.0)
    available = np.nan_to_num(polygons[availability_field].to_numpy(dtype=float), nan=0.0)
    return pop * (1.0 - available)

def calculate_easd_per_building(rps, naff_matrix):
    """
    Trapezoidal integration of EASD over exceedance probability F = 1/RP,
    for many buildings at once:
        EASD_s = integral_0^1 N_aff,s(p) dp

    rps : 1D array-like of return periods, length m (unique, >= 1).
    naff_matrix : (n_assets, m) people affected; column j belongs to rps[j].
                 NaN is treated as 0 (service available / not assessed).

    Tails:
    - rare tail: linear extrapolation to F = 0 from the two rarest events,
      flattened where N_aff decreases towards the rarest event (a building
      should not "regain" affected people as flooding gets worse).
    - frequent tail: linear extrapolation to N_aff = 0, F capped at 1.

    returns: (easd array of length n_assets, number of assets where the flat
              rare tail was used)
    """
    rps = np.asarray(rps, dtype=float)
    N = np.asarray(naff_matrix, dtype=float)
    if N.ndim != 2 or N.shape[1] != rps.size:
        raise ValueError("naff_matrix must be (n_assets, len(rps))")
    if rps.size < 2:
        raise ValueError("Need at least two return periods.")
    if np.unique(rps).size != rps.size or np.any(rps < 1):
        raise ValueError("Return periods must be unique and >= 1.")

    all_nan = np.all(~np.isfinite(N), axis=1)
    N = np.clip(np.nan_to_num(N, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)

    # sort columns by exceedance probability F ascending (rarest event first)
    F = 1.0 / rps
    order = np.argsort(F)
    F = F[order]
    N = N[:, order]

    # core trapezoidal integration
    easd = np.sum(0.5 * (N[:, :-1] + N[:, 1:]) * np.diff(F), axis=1)

    # low-probability tail: extrapolate from the two rarest events to F = 0
    f1, f2 = F[0], F[1]
    n1, n2 = N[:, 0], N[:, 1]
    slope = (n1 - n2) / (f1 - f2)
    n_flat = int(np.sum((slope > 0) & (n1 > 0)))
    slope = np.minimum(slope, 0.0)
    n_at_0 = n1 - slope * f1
    easd += np.where(n1 > 0, 0.5 * (n1 + n_at_0) * f1, 0.0)

    # high-probability tail: extrapolate from the two most frequent events to N_aff = 0
    fa, fb = F[-2], F[-1]
    na_, nb = N[:, -2], N[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_at_0 = np.where(na_ > nb, fb - nb * ((fb - fa) / (nb - na_)), 1.0)
    f_at_0 = np.clip(f_at_0, fb, 1.0)
    easd += np.where(nb > 0, 0.5 * (f_at_0 - fb) * nb, 0.0)

    easd[all_nan] = np.nan
    return easd, n_flat

def run_easd_analysis(CRS, event_rasters, G_road, G_power, thresholds_elec,
                      inp_file, thresholds_water, pump_power_map, polygons_path,
                      out_dir, target_node=None, facility_dependencies=None,
                      facility_access_method="simple", facility_time_threshold=None,
                      pop_field="pop_bld_in", save_per_event=True, events_crs=None):
    """
    Runs run_disruption_analysis (1_networks_analysis.py) once per flood
    event and integrates the number of people without each CI service over
    exceedance probability to obtain the Expected Annual Service Disruption
    index (Eq. 4). Sectors are summed per building for the aggregated
    EASD_total.

    Key assumption: only the number of people affected by an outage is
    considered, not outage duration (see publication text for justification).

    param:
    CRS : str or CRS, e.g. 'EPSG:27700'
    event_rasters : dict {return_period: flood_raster_path}, e.g.
                    {5: 'flood_depth_T0005.asc', ..., 1000: 'flood_depth_T1000.asc'}..
    G_road, G_power, thresholds_elec, inp_file, thresholds_water,
    pump_power_map, polygons_path, target_node, facility_dependencies,
    facility_access_method, facility_time_threshold : same as
    run_disruption_analysis, passed straight through for every event.
    out_dir : output directory (per-event .gpkg, buildings_easd.gpkg and
              easd_result.txt written here).
    pop_field : population-per-building column already present in
                polygons_path (pop_bld_in from 3_assign_census_to_buildings.py).
    save_per_event : keep the per-event service-loss .gpkg. Set False to
                     delete them once used (only buildings_easd.gpkg is kept).
    events_crs : CRS to assume for any event_rasters entry that has no
                embedded CRS (e.g. an .asc grid). Defaults to CRS when not
                given. Passed through to run_disruption_analysis for every
                event.

    returns:
    easd_totals : dict, aggregated EASD per sector and 'total'.
    buildings_out : gdf, one row per building with easd_<sector> and easd_total.
    """
    os.makedirs(out_dir, exist_ok=True)

    sectors = {"power": "power_availability", "water": "water_availability", "road": "road_availability"}
    if target_node is not None:
        sectors["healthcare"] = f"CI_{target_node}_service"

    exposure = gpd.read_file(polygons_path)
    n_buildings = len(exposure)
    rps_sorted = sorted(event_rasters)
    naff_store = {s: np.full((n_buildings, len(rps_sorted)), np.nan) for s in sectors}

    for j, rp in enumerate(rps_sorted):
        raster = event_rasters[rp]
        print(f"--- Event T={rp} yr : {raster}")
        event_path = os.path.join(out_dir, f"service_loss_T{int(rp):04d}.gpkg")

        polygons, _, _, _ = na.run_disruption_analysis(
            CRS, raster, G_road, G_power, thresholds_elec,
            inp_file, thresholds_water, pump_power_map, polygons_path, event_path,
            target_node=target_node, facility_dependencies=facility_dependencies,
            facility_access_method=facility_access_method,
            facility_time_threshold=facility_time_threshold,
            events_crs=events_crs)

        for sector, col in sectors.items():
            naff_store[sector][:, j] = people_affected(polygons, col, pop_field)

        if not save_per_event:
            try:
                os.remove(event_path)
            except OSError:
                pass

    buildings_out = exposure.copy()
    easd_totals = {}
    for sector in sectors:
        easd_b, n_flat = calculate_easd_per_building(rps_sorted, naff_store[sector])
        buildings_out[f"easd_{sector}"] = easd_b
        easd_totals[sector] = float(np.nansum(easd_b))
        if n_flat:
            print(f"    [{sector}] {n_flat} buildings have fewer people affected at the "
                  f"rarest event than the next one; flat rare-event tail used for them.")

    easd_cols = [f"easd_{s}" for s in sectors]
    buildings_out["easd_total"] = buildings_out[easd_cols].sum(axis=1, skipna=True)
    easd_totals["total"] = float(buildings_out["easd_total"].sum())

    out_path = os.path.join(out_dir, "buildings_easd.gpkg")
    na.safe_for_gpkg(buildings_out).to_file(out_path, driver="GPKG")

    lines = [f"EASD_{s} = {v:,.2f}" for s, v in easd_totals.items() if s != "total"]
    report = ("Expected Annual Service Disruption (people affected, integrated over exceedance probability)\n"
              + "\n".join(lines)
              + f"\nEASD_total = {easd_totals['total']:,.2f}\n"
                f"Events (return periods): {rps_sorted}\n")
    with open(os.path.join(out_dir, "easd_result.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nPer-building EASD written to: {out_path}")
    for s, v in easd_totals.items():
        print(f"    EASD_{s} = {v:,.2f}")
    print(f"Summary written to: {os.path.join(out_dir, 'easd_result.txt')}")

    return easd_totals, buildings_out


if __name__ == "__main__":
    CRS = 'EPSG:27700'
    buildings = 'data/buildings.gpkg'  # must contain the population column (pop_bld_in)

    # Networks
    G = ox.io.load_graphml('data/road_network.graphml')
    G_power = ox.io.load_graphml('data/power_network.graphml')
    water_inp = 'data/water_network.inp'
    facility_node = 0  # node ID of the critical facility in the road network

    # Flood depth functionality thresholds (m). Road depths are in the functions.
    # 99 = component assumed not to fail
    thresholds_power = {"substation": 0.3, "transformer": 0.30, "pole": 99,
                        "primary line": 99, "secondary line": 99}
    thresholds_water = {'Pumps': 0.3, 'Reservoirs': 1.2, 'Tanks': 0.3}

    # Dependencies (example IDs)
    water_power_dependency = {'pump_1': ['transformer_1']}
    facility_dependency = {'power': ['transformer_2', 'transformer_3'],
                           'water': ['junction_1', 'junction_2']}

    # Event set for the expected annual service disruption analysis
    return_periods = [5, 10, 20, 30, 50, 100, 150, 200, 500, 1000]
    easd_events = {rp: f'data/hazard/flood_depth_T{rp:04d}.asc' for rp in return_periods}
    easd_out_dir = 'results/easd'

    easd_totals, buildings_easd = run_easd_analysis(
        CRS, easd_events,
        G, G_power, thresholds_power,
        water_inp, thresholds_water, water_power_dependency,
        buildings, easd_out_dir,
        target_node=facility_node,
        facility_dependencies=facility_dependency,
        events_crs=CRS)