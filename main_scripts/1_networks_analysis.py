import os
import osmnx as ox
import geopandas as gpd
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from collections import Counter
import wntr
from copy import deepcopy
import warnings
from scipy.spatial import cKDTree


def safe_for_gpkg(gdf):
    """
    GeoPackage reserves 'fid' as its integer primary key. Rename any existing
    attribute column called 'fid' (any case) to '<name>_orig' so writing works.
    """
    fid_like = [c for c in gdf.columns if c.lower() == "fid" and c != gdf.geometry.name]
    if fid_like:
        gdf = gdf.rename(columns={c: f"{c}_orig" for c in fid_like})
    return gdf


# ===================================================
# --- 1. Road network analysis functions ---
# ===================================================

def road_flood_impact(G, flood_raster_path, closure_threshold=0.3, slow_min=0.1, slow_max=0.3, speed_reduction=20, sampling_length=0.5, events_crs=None):
    """
    Reprojects G to raster CRS, removes edges if flood depth>0.3, reduces speed limit by 20km/h if depth 0.1-0.3m
    Key assumption: Edge is removed entirely even if partially flooded

    G : osmnx multidigraph with speed_kph and travel_time attribute

    sampling_length: Sample interval for road segments to determine max flood depth. Increase if runtime slow and do sensivity check.

    events_crs: CRS to assume when the raster itself has no embedded CRS (e.g.
    an Esri ASCII grid / .asc file, which never carries one). Ignored if the
    raster already has its own CRS.

    returns
    -----
    G_impacted: osmnx MultiDiGraph
    """

    with rasterio.open(flood_raster_path) as src:
        crs = src.crs if src.crs is not None else events_crs
        if crs is None:
            raise ValueError(f"'{flood_raster_path}' has no CRS and no events_crs was given.")
        print(f"Flood depth raster file crs: {crs}. Reprojecting osmnx graph")

        G_proj = ox.projection.project_graph(G, to_crs=crs)

        nodes, edges = ox.convert.graph_to_gdfs(G_proj)

        edges_to_remove = []
        edges_to_slow = []

        for idx, row in edges.iterrows():
            geom = row.geometry
            length = geom.length
            distances = np.arange(0, length + sampling_length, sampling_length)

            points = [geom.interpolate(d) for d in distances]
            coords = [(p.x, p.y) for p in points]

            try:
                values = list(src.sample(coords))
                values = np.array(values).flatten()
                values = values[~np.isnan(values)]

                if len(values) == 0:
                    continue

                max_depth = np.max(values)

                if max_depth > closure_threshold:
                    edges_to_remove.append(idx)
                elif slow_min <= max_depth <= slow_max:
                    edges_to_slow.append(idx)

            except Exception as e:
                print(f"Skipping edge {idx}: {e}")
                continue

    G_mod = G_proj.copy()

    # Edge removal
    G_mod.remove_edges_from(edges_to_remove)

    # Speed limit reduction
    for u, v, k in edges_to_slow:
        if "speed_kph" in G_mod[u][v][k]:
            # Ensure speed doesn't go below 5 km/h
            G_mod[u][v][k]["speed_kph"] = max(
                G_mod[u][v][k]["speed_kph"] - speed_reduction, 5
            )

    # update travel time
    G_mod = ox.routing.add_edge_travel_times(G_mod)

    print(f"Removed edges: {len(edges_to_remove)}")
    print(f"Slowed edges: {len(edges_to_slow)}")

    return G_mod

def edge_accessibility(G_impacted, G_original, target_node, method="simple", time_threshold=None, weight="travel_time"):
    """
    Determines which edges can access a target node in the graph, so that they can be used later to determine
    house/ facility accessibility.

    Assumption: Road directionality remains the same even in a disaster setting.

    param:
    G_impacted: netxorkx.MultiDiGraph, with removed/ slowed down edges
    G_original: full road network
    target_node: node id of target CI
    method: str
        "simple" checks for simple accessibility
        "time constrained" checks for max travel time (secs)
    weight: edge weight to consider (default = travel_time)

    Returns
    G_out: MultiDiGraph
        Graph with new edge attribute 'accessible'
    """

    G_out = G_original.copy()
    G_imp = G_impacted.copy()

    # Reversing graph to compute paths to target node, so reverse direction
    G_rev = G_imp.reverse()

    if method == "simple":
        reachable_nodes = nx.descendants(G_rev, target_node)
        reachable_nodes.add(target_node)
    elif method == "time constrained":
        if time_threshold is None:
            raise ValueError("time_threshold required")

        travel_times = nx.single_source_dijkstra_path_length(
            G_rev,
            target_node,
            weight=weight
        )
        reachable_nodes = {
            node for node, t in travel_times.items()
            if t <= time_threshold
        }
    else:
        raise ValueError("method must be 'simple' or 'time constrained'")

    l = 0
    # edge accessibility
    for u,v,k in G_imp.edges(keys=True):
        #edge is accessible if BOTH nodes can reach the target CI
        if u in reachable_nodes and v in reachable_nodes:
            G_imp[u][v][k]["accessible"] = 1
            l = l + 1
        else:
            G_imp[u][v][k]["accessible"] = 0

    # Transfering values to full road network
    for u, v, k in G_out.edges(keys=True):
        G_out[u][v][k]["accessible"] = 0
    matched_edges = 0
    for u,v,k in G_imp.edges(keys=True):
        if G_out.has_edge(u, v, k):
            G_out[u][v][k]["accessible"] = G_imp[u][v][k]["accessible"]
            matched_edges += 1

    print(f"Accesibility analysis finished. No of reachable nodes: {len(reachable_nodes)}. No of reachable edges:{l}. Edges tranferred: {matched_edges}, while total edges"
          f"in full graph {G_out.number_of_edges()}")

    return G_out

def assign_building_accessibility(polygons_path, G, user_crs, output_path):
    """
    Assign accessibility to CI facility for each polygon representing a building. It uses centroid
    of building to determine the closest edge.
    Key assumptions: 1. Single access road for each building
    2. Closest road (edge) to the centroid of the building.

    param:
    G: networkx.MultiDiGraph, full road network which contains edge attribute accessible 0 or 1
    polygons_path: path to .gpkg containing building (e.g. houses) polygons
    user_crs: str or CRS. CRS to use for projections to ensure consistency. (e.g. 'EPSG:27700')
    output_path: path to save .gpkg

    returns:
    polygons_gdf, polygons with accesible attribute
    """

    # projections
    G_proj = ox.projection.project_graph(G, to_crs=user_crs)
    nodes, edges = ox.convert.graph_to_gdfs(G_proj)

    polygons = gpd.read_file(polygons_path)
    polygons = polygons.to_crs(user_crs)

    #not optimal code consider using alternative approach
    x = polygons.geometry.centroid.x.tolist()
    y = polygons.geometry.centroid.y.tolist()
    nearest_edge_ids = ox.distance.nearest_edges(G_proj, x, y)
    accessibility_values = [edges.loc[(u, v, k), 'accessible'] for u, v, k in nearest_edge_ids]
    polygons["accessible"] = accessibility_values


    safe_for_gpkg(polygons).to_file(output_path, driver="GPKG")

    print(f"Saved to {output_path}")
    print(f"Total building polygons: {len(polygons)}")
    print(f"Accessible buildings: {polygons['accessible'].sum()}")
    print(f"Inaccessible buildings: {(polygons['accessible'] == 0).sum()}")

    return polygons

def road_disruption(G_original, G_impacted, polygons_path, user_crs, output_path):
    """
    Assigns local road service disruption, if its nearest access road (edge in the original network)
    was removed by flooding (i.e. no longer present in G_impacted). Slowed edges still count as available.

    Key assumption: single access road per building.

    param:
    G_original : MultiDiGraph, full road network.
    G_impacted : MultiDiGraph, impacted road network (output of road_flood_impact).
    polygons_path : path to .gpkg of building polygons.
    user_crs: str or CRS. CRS to use for projections to ensure consistency. (e.g. 'EPSG:27700')
    output_path : path to save .gpkg.

    returns:
    polygons : gdf with 'road_availability' (1 = local road intact, 0 = flooded).
    """
    # projections
    G_proj = ox.projection.project_graph(G_original, to_crs=user_crs)
    polygons = gpd.read_file(polygons_path).to_crs(user_crs)

    # find nearest road
    x = polygons.geometry.centroid.x.values
    y = polygons.geometry.centroid.y.values
    nearest_edge_ids = ox.distance.nearest_edges(G_proj, x, y)

    # check availability
    road_available = [1 if G_impacted.has_edge(u, v, k) else 0 for (u, v, k) in nearest_edge_ids]
    polygons["road_availability"] = road_available

    # outputs
    safe_for_gpkg(polygons).to_file(output_path, driver="GPKG")

    n_total = len(polygons)
    n_cut = road_available.count(0)
    print(f"Total buildings : {n_total}\n  Local road flooded : {n_cut}")

    return polygons

# Helper functions
def plot_graph_nodeIDs(G):
    fig, ax= ox.plot.plot_graph(G, node_size=10, edge_linewidth=0.5, show=False, close=False)
    # Get node positions
    for node, data in G.nodes(data=True):
        x = data['x']
        y = data['y']
        ax.text(x, y, str(node), fontsize=6, color='red')
    plt.show()

def plot_graph_disrupted(G):

    # Convert graph to GeoDataFrame
    edges = ox.convert.graph_to_gdfs(G, nodes=False)

    # Split edges
    edges_accessible = edges[edges["accessible"] == 1]
    edges_inaccessible = edges[edges["accessible"] == 0]

    # Plot
    fig, ax = plt.subplots(figsize=(10, 10))

    edges_accessible.plot(ax=ax, linewidth=1, color='lightgrey')
    edges_inaccessible.plot(ax=ax, linewidth=1, color='red')
    plt.show()

# ===================================================
# --- 2. Electricity network analysis functions ---
# ===================================================

def pnet_flood_impact(G, flood_raster_path, thresholds, sampling_length=0.5, events_crs=None):
    """
    Reprojects G to raster CRS, removes nodes or edges according to thresholds dictionary.
    Edge is removed entirely even if partially flooded.

    param:
    G : multidigraph of power netowrk

    flood_raster_path : path where the flood raster is stored

    thresholds: dict flood depth threshold (in raster units, e.g. metres) per asset_type.
    components with sampled depth >= threshold are removed,
    asset types absent from this dict are never removed.

    sampling_length: Sample interval for edge segments to determine max flood depth.
    Increase if runtime slow and do sensivity check.

    events_crs: CRS to assume when the raster itself has no embedded CRS (e.g.
    an Esri ASCII grid / .asc file, which never carries one). Ignored if the
    raster already has its own CRS.

    returns:
    G_out: MultiDiGraph without flooded components
    """
    with rasterio.open(flood_raster_path) as src:
        crs = src.crs if src.crs is not None else events_crs
        if crs is None:
            raise ValueError(f"'{flood_raster_path}' has no CRS and no events_crs was given.")
        nodata = src.nodata
        print(f"Flood depth raster CRS: {crs}. Reprojecting OSMnx graph...")

        G_proj = ox.projection.project_graph(G, to_crs=crs)
        _, edges = ox.convert.graph_to_gdfs(G_proj)
        G_out = G_proj.copy()

        # sample nodes
        nodes_to_remove = []

        for node, data in G_out.nodes(data=True):
            asset_type = data.get("asset_type")
            threshold = thresholds.get(asset_type)
            if threshold is None:
                continue

            x, y = data.get("x"), data.get("y")
            if x is None or y is None:
                warnings.warn(f"Node {node} ({asset_type}) missing x/y — skipping.")
                continue

            depth = float(next(src.sample([(x, y)]))[0])
            if nodata is not None and depth == nodata:
                depth = 0.0
            depth = max(0.0, depth)

            if depth >= threshold:
                nodes_to_remove.append(node)

        # sample edges
        edges_to_remove = []

        for idx, row in edges.iterrows():
            asset_type = row.get("asset_type")
            threshold = thresholds.get(asset_type)
            if threshold is None:
                continue

            geom = row.geometry
            if geom is None:
                continue

            length = geom.length
            distances = np.arange(0, length + sampling_length, sampling_length)
            points = [geom.interpolate(d) for d in distances]
            coords = [(p.x, p.y) for p in points]

            try:
                values = np.array(list(src.sample(coords)), dtype=float).flatten()
                if nodata is not None:
                    values = values[values != nodata]
                values = values[~np.isnan(values)]
                values = np.maximum(values, 0.0)

                if len(values) == 0:
                    continue

                if np.max(values) >= threshold:
                    edges_to_remove.append(idx)

            except Exception as e:
                warnings.warn(f"Skipping edge {idx}: {e}")
                continue

    counts = Counter(G_out.nodes[n].get("asset_type") for n in nodes_to_remove)
    counts.update(G_out.edges[u, v, k].get("asset_type") for u, v, k in edges_to_remove)
    print("Flooded components: " + ", ".join(f"{c} {t}" for t, c in counts.items()))

    # remove components
    G_out.remove_edges_from(edges_to_remove)
    G_out.remove_nodes_from(nodes_to_remove)

    return G_out

def pservice_disruption(polygons_path, G, G_impacted, user_crs, output_path):
    """
    Assesses power service availability. It uses the centroid of each building and snaps it
    to the nearest pole or transformer node in the power network. Checks reachability from substation.

    param:
    G: MultiDiGraph, full directed power network
    G_impacted: MultiDIGraph, impacted directed power network (with missing nodes and edges)
    polygons_path: path to .gpkg containing building (e.g. houses) polygons
    user_crs: str or CRS. CRS to use for projections to ensure consistency. (e.g. 'EPSG:27700')
    output_path: path to save .gpkg

    returns:
    buildings : gdf with power_availability – 1 if reachable from substation, 0 if not.
    """

    # correct projections
    G_proj = ox.projection.project_graph(G, to_crs=user_crs)
    G_impacted_proj = ox.projection.project_graph(G_impacted, to_crs=user_crs)
    buildings = gpd.read_file(polygons_path).to_crs(user_crs)

    # identify substation node
    substation_nodes = [n for n, d in G_impacted_proj.nodes(data=True) if d.get("asset_type") == "substation"]
    if not substation_nodes:
        raise ValueError("No substation node found in G_impacted. Check whether flooded or not present at all.")
    substation = substation_nodes[0]

    # nearest node snapping to poles or transformers only
    candidate_nodes = [n for n, d in G_proj.nodes(data=True)
        if d.get("asset_type") in {"pole", "transformer"}
        and not d.get("is_bypass", False)]
    if not candidate_nodes:
        raise ValueError("No pole or transformer nodes found in G.")
    G_candidates = G_proj.subgraph(candidate_nodes)
    centroids = buildings.geometry.centroid
    snapped = ox.distance.nearest_nodes(G_candidates, X=centroids.x.values, Y=centroids.y.values)

    # traverse primary lines only
    primary_edges = [(u, v, k) for u, v, k, d in G_impacted_proj.edges(keys=True, data=True)
        if d.get("asset_type") == "primary line"]
    G_primary = G_impacted_proj.edge_subgraph(primary_edges)
    powered_transformers = (
        {n for n in nx.descendants(G_primary, substation)
         if G_impacted_proj.nodes[n].get("asset_type") == "transformer"}
        if substation in G_primary else set()
    )

    # traverse secondary lines
    secondary_edges = [(u, v, k) for u, v, k, d in G_impacted_proj.edges(keys=True, data=True)
        if d.get("asset_type") == "secondary line"]
    G_secondary = G_impacted_proj.edge_subgraph(secondary_edges)
    reachable_nodes = set(powered_transformers)
    for t in powered_transformers:
        if t in G_secondary:
            reachable_nodes.update(nx.descendants(G_secondary, t))

    # assign power availability
    buildings["p_node"] = snapped
    buildings["power_availability"] = [1 if node in reachable_nodes else 0 for node in snapped]

    n_total = len(buildings)
    n_no_power = (buildings["power_availability"] == 0).sum()
    print(f"Buildings assessed : {n_total}\n without power : {n_no_power} ({100 * n_no_power / n_total:.1f})")

    safe_for_gpkg(buildings).to_file(output_path, driver="GPKG")
    print(f"Service disruption assessment saved to: {output_path}")

    return buildings

# ===================================================
# --- 3. Water network analysis functions ---
# ===================================================

def wnet_flood_impact(inp_file, flood_raster_path, thresholds):
    """
    Determines impacts to epanet network. Assumed components at risk Pumps, Tanks and Reservoirs.
    Important: CRS assumption. Flood raster and epanet model are assumed to be in the same CRS.
    Pumps: If either node is flooded the pump is set to CLOSED.
    If there is a ``Bypass_<pump_id>`` (e.g. ``Bypass_P_01``) it is set to OPEN.
    Reservoirs, tanks: all links are set to closed (effectively isolating it from the network)

    parameters:
    inp_file: original epanet network
    flood_raster_path: path to flood raster
    thresholds: dictionary with flood depth values

    returns:
    wntr network with closed components that are deemed failed
    """
    warnings.warn("Water network impact assessment. Assuming .inp and flood raster have the same CRS")

    impacted_wn = deepcopy(wntr.network.WaterNetworkModel(inp_file))
    CLOSED = wntr.network.LinkStatus.Closed
    OPEN = wntr.network.LinkStatus.Open
    failed_pumps = []
    failed_reservoirs = []
    failed_tanks = []

    # helper functions
    def _sample_depth(src, x, y):
        try:
            value = next(src.sample([(x, y)]))[0]
            if src.nodata is not None and value == src.nodata:
                return 0.0
            return max(0.0, float(value))
        except Exception:
            return 0.0

    def _close_all_connected_links(node_name):
        closed = []
        for link_name in impacted_wn.get_links_for_node(node_name):
            impacted_wn.get_link(link_name).initial_status = CLOSED
            closed.append(link_name)
        return closed

    with rasterio.open(flood_raster_path) as src:

        # 1. Pumps
        if 'Pumps' in thresholds:
            thresh = thresholds['Pumps']
            for name in impacted_wn.pump_name_list:
                pump = impacted_wn.get_link(name)
                x1, y1 = impacted_wn.get_node(pump.start_node_name).coordinates
                x2, y2 = impacted_wn.get_node(pump.end_node_name).coordinates
                depth_n1 = _sample_depth(src, x1, y1)
                depth_n2 = _sample_depth(src, x2, y2)

                if depth_n1 >= thresh or depth_n2 >= thresh:
                    pump.initial_status = CLOSED
                    failed_pumps.append(name)

                    # Open bypass pipe if one exists
                    bypass_name = f'Bypass_{name}'
                    if bypass_name in impacted_wn.pipe_name_list:
                        impacted_wn.get_link(bypass_name).initial_status = OPEN
                        print(f"  [flood_impact] Pump '{name}' closed, bypass '{bypass_name}' opened.")
                    else:
                        print(f"  [flood_impact] Pump '{name}' closed, (no bypass pipe found).")

        # 2. Reservoirs
        if 'Reservoirs' in thresholds:
            thresh = thresholds['Reservoirs']
            for name in impacted_wn.reservoir_name_list:
                x, y = impacted_wn.get_node(name).coordinates
                if _sample_depth(src, x, y) >= thresh:
                    closed_links = _close_all_connected_links(name)
                    failed_reservoirs.append(name)
                    print(f"  [flood_impact] Reservoir '{name}' flooded "
                          f"→ closed links: {closed_links}.")

        # 3. Tanks
        if 'Tanks' in thresholds:
            thresh = thresholds['Tanks']
            for name in impacted_wn.tank_name_list:
                x, y = impacted_wn.get_node(name).coordinates
                if _sample_depth(src, x, y) >= thresh:
                    closed_links = _close_all_connected_links(name)
                    failed_tanks.append(name)
                    print(f"  [flood_impact] Tank '{name}' flooded "
                          f"→ closed links: {closed_links}.")

        # 4. Summary
        total = len(failed_pumps) + len(failed_reservoirs) + len(failed_tanks)
        print(f"\n[flood_impact] {total} component(s) failed:")
        if failed_pumps:      print(f"  Pumps      ({len(failed_pumps)}): {failed_pumps}")
        if failed_reservoirs: print(f"  Reservoirs ({len(failed_reservoirs)}): {failed_reservoirs}")
        if failed_tanks:      print(f"  Tanks      ({len(failed_tanks)}): {failed_tanks}")
        if total == 0:        print("  None — no components exceeded flood thresholds.")


    return impacted_wn

def wservice_disruption(polygons_path, inp_impacted, output_path,
                        required_pressure=20, minimum_pressure=15, pressure_exponent=0.5):
    """
    Assesses water service availability. Analysis is PDA. Partial service is not considered (change to minimum for this).
    Buildings are assigned to the nearest node. Modify synthetic water network function for more detailed mapping.

    param:
    polygons_path : path to .gpkg containing building (e.g. houses) polygons.
    inp_impacted : path to the flood impacted .inp file or wn
    output_path : path to save .gpkg
    required_pressure, minimum_pressure, pressure_exponent : PDA parameters

    returns:
    polygons : GeoDataFrame, building polygons with added columns.
    node_pressure : pandas Series, junction name -> pressure (m) from this PDA run.
    Returned so callers (e.g. apply_dependencies_to_facility) can use it instead of re-running the sim.
    """

    # 1. wntr simulation and pressure at nodes determination
    if isinstance(inp_impacted, wntr.network.WaterNetworkModel):
        wn = deepcopy(inp_impacted)
    else:
        wn = wntr.network.WaterNetworkModel(inp_impacted)
    wn.options.hydraulic.demand_model = 'PDA'
    wn.options.hydraulic.required_pressure = required_pressure
    wn.options.hydraulic.minimum_pressure = minimum_pressure
    wn.options.hydraulic.pressure_exponent = pressure_exponent
    sim = wntr.sim.EpanetSimulator(wn)
    results = sim.run_sim()

    pressure = results.node['pressure'].iloc[-1]
    junction_names = wn.junction_name_list
    node_pressure = pressure.reindex(junction_names)

    # 2. Determine closest demand junction for each building polygon

    coords = np.array([wn.get_node(n).coordinates for n in junction_names])
    tree = cKDTree(coords)

    polygons = gpd.read_file(polygons_path)
    centroids = polygons.geometry.centroid
    xy = np.column_stack([centroids.x.values, centroids.y.values])

    _, idx = tree.query(xy, k=1)
    nearest_node = [junction_names[i] for i in idx]
    polygons["wd_node"] = nearest_node
    polygons["node_pressure"] = node_pressure.loc[nearest_node].values

    # 3. Determine service availability
    # isolated/disconnected nodes may come back as NaN: treat as lost service
    # partial service is not considered, change to minimum if needed
    served = polygons["node_pressure"] >= required_pressure
    polygons["water_availability"] = served.fillna(False).astype(int)

    safe_for_gpkg(polygons).to_file(output_path, driver="GPKG")

    n_total = len(polygons)
    n_lost = (polygons["water_availability"] == 0).sum()
    print(f"Total buildings    : {n_total}\n"
          f"  Lost water service {n_lost}\n")

    return polygons, node_pressure

# ===================================================
# --- 4. Interdependency analysis functions ---
# ===================================================

def online_power_nodes(G_power_impacted):
    """
    Same as pservice disruption but without buildings, to use for CI networks interdependencies.

    parameters:
    G_power_impacted: MultiDIGraph, impacted directed power network (with missing nodes and edges)
    returns:
    online_nodes: Nodes that have power (poles, transformers, substations)
    """

    # identify substation node
    substation_nodes = [n for n, d in G_power_impacted.nodes(data=True) if d.get("asset_type") == "substation"]
    if not substation_nodes:
        raise ValueError("No substation node found in G_impacted. Check whether flooded or not present at all.")
    substation = substation_nodes[0]

    # traverse primary lines only
    primary_edges = [(u, v, k) for u, v, k, d in G_power_impacted.edges(keys=True, data=True)
        if d.get("asset_type") == "primary line"]
    G_primary = G_power_impacted.edge_subgraph(primary_edges)
    powered_transformers = (
        {n for n in nx.descendants(G_primary, substation)
         if G_power_impacted.nodes[n].get("asset_type") == "transformer"}
        if substation in G_primary else set()
    )

    # traverse secondary lines
    secondary_edges = [(u, v, k) for u, v, k, d in G_power_impacted.edges(keys=True, data=True)
        if d.get("asset_type") == "secondary line"]
    G_secondary = G_power_impacted.edge_subgraph(secondary_edges)
    online_nodes = set(powered_transformers)
    for t in powered_transformers:
        if t in G_secondary:
            online_nodes.update(nx.descendants(G_secondary, t))

    return online_nodes

def apply_power_dependency_to_water(wn_impacted, G_power_impacted, pump_power_map):
    """
    Closes pumps that lose power (and opens the bypass pipe if it exists).
    Can accommodate redundant power sources (multiple transformers).

    parameters:
    wn_impacted : wntr.network.WaterNetworkModel, output of wnet_flood_impact.
    G_power_impacted : MultiDiGraph, output of pnet_flood_impact.
    pump_power_map : dict, Pump ID: Transformer_id(s) (LIST of str).

    returns:
    wn_out : wntr.network.WaterNetworkModel, with additional pumps closed due to power loss.
    """
    online_power_components = online_power_nodes(G_power_impacted)

    # find the graph node id of the transformer id name
    transformer_lookup = {
        str(data["transformer_id"]): node
        for node, data in G_power_impacted.nodes(data=True)
        if data.get("transformer_id") is not None
    }

    wn_out = deepcopy(wn_impacted)
    CLOSED = wntr.network.LinkStatus.Closed
    OPEN = wntr.network.LinkStatus.Open

    indirectly_failed = []

    for pump_name in wn_out.pump_name_list:
        pump = wn_out.get_link(pump_name)
        if pump.initial_status == CLOSED:
            continue  # already closed

        power_nodes = pump_power_map.get(pump_name)
        if not power_nodes:
            raise ValueError(f"{pump_name} has no defined power dependency")

        is_powered = any(transformer_lookup.get(str(t_id)) in online_power_components for t_id in power_nodes)

        if not is_powered:
            pump.initial_status = CLOSED
            indirectly_failed.append(pump_name)
            bypass_name = f"Bypass_{pump_name}"
            if bypass_name in wn_out.pipe_name_list:
                wn_out.get_link(bypass_name).initial_status = OPEN
                print(f" Pump '{pump_name}' without power closed, bypass pipe '{bypass_name}' opened.")
            else:
                print(f"  Pump '{pump_name}' without power closed (no bypass pipe found).")

    print(f"{len(indirectly_failed)} pump(s) failed due to power loss.")

    return wn_out

def apply_dependencies_to_facility(node_pressures, G_power_impacted, dependencies_map):
    """
    Evaluate the functionality of a single facility (e.g. hospital). If there are more, iteration required.
    Functional = all dependencies are satisfied, as follows:
    power : at least one listed transformer_id still online
    water : at least one listed junction at/above required_pressure (20 m)

    param:
    node_pressures : pandas Series (junction name -> pressure) from the PDA run performed in
    wservice_disruption (run_disruption_analysis).
    G_power_impacted : MultiDiGraph, output of pnet_flood_impact.
    dependencies_map : dict, {'power': [transformer_id (e.g. '15'), ...], 'water': [junction_name, ...]}, where
    the facility takes services from. Redundancies accounted for, i.e. at least one source needed.

    returns:
    operational : bool
    """
    # Electricity check
    online = online_power_nodes(G_power_impacted)
    transformer_lookup = {str(d["transformer_id"]): n for n, d in G_power_impacted.nodes(data=True)
                          if d.get("transformer_id") is not None}
    power_ids = dependencies_map.get("power", [])
    power_ok = (not power_ids) or any(transformer_lookup.get(str(t)) in online for t in power_ids)

    # Water check
    required_pressure = 20 # change as needed
    water_ids = dependencies_map.get("water", [])
    water_ok = (not water_ids) or any(float(node_pressures.get(str(j), 0.0)) >= required_pressure for j in water_ids)

    operational = water_ok and power_ok

    return operational

def run_disruption_analysis(CRS, flood_raster_path, G_road, G_power, thresholds_elec,
                            inp_file, thresholds_water, pump_power_map, polygons_path, output_path,
                            target_node=None, facility_dependencies=None,
                            facility_access_method="simple", facility_time_threshold=None,
                            events_crs=None):
    """
    Runs the multi-network flood disruption pipeline and produces a single .gpkg,
    in which every building polygon has additional 0/1 columns per service:
    road_availability : 1 = nearest access road not flooded
    power_availability : 1 = snapped pole/transformer still fed from substation
    water_availability : 1 = nearest junction at/above required pressure, PDA
    CI_<node>_service : 1 = hospital operational and reachable through road network

    SOS: epanet .inp needs to be in the same CRS as everything

    param:
    CRS : str or CRS, e.g. 'EPSG:27700'
    flood_raster_path : path to flood depth raster
    G_road : MultiDiGraph, full road network
    G_power : MultiDiGraph, full power network (with asset_type attributes)
    thresholds_elec : dict, asset_type -> flood depth threshold (m). See also other
    functions above.
    inp_file : path to .inp file
    thresholds_water : dict with keys among {'Pumps', 'Reservoirs', 'Tanks'}. See also
    other functions above
    pump_power_map : dict, Pump ID: Transformer_id(s) (LIST of str).. Where pumps get power from.
    polygons_path : path to .gpkg with building polygons.
    output_path : output path for .gpkg.
    target_node : node id of target CI in G_road. If None, facility_availability is not computed.
    facility_dependencies : dict for apply_dependencies_to_facility, e.g. {'power': ['15'], 'water': ['J_23', 'J_24']}.
    facility_access_method : "simple" or "time constrained", passed to edge_accessibility (default "simple").
    facility_time_threshold : max travel time (secs), required if facility_access_method == "time constrained".
    events_crs : CRS to assume for flood_raster_path if it has no embedded CRS
    (e.g. an .asc grid). Defaults to CRS (the user CRS) when not given. Passed
    through to road_flood_impact / pnet_flood_impact.

    returns:
    polygons : gdf with added columns
    node_pressure : pandas Series (junction -> pressure) from the PDA run.
    impacted : dict {'road': G, 'power': G, 'water': wn} impacted networks.
    facility_operational : bool or None.
    """

    if events_crs is None:
        events_crs = CRS

    # CRS checks. Perhaps redundant, check again
    with rasterio.open(flood_raster_path) as src:
        raster_crs = src.crs
    if raster_crs is None:
        warnings.warn(f"'{flood_raster_path}' has no embedded CRS (e.g. .asc grid); "
                      f"assuming events_crs ({events_crs}).")
    elif rasterio.crs.CRS.from_user_input(CRS) != raster_crs:
        warnings.warn(f"User CRS ({CRS}) differs from flood raster CRS ({raster_crs}).")

    # paths for intermediate results
    base, ext = os.path.splitext(output_path)
    tmp_road = f"{base}_step1_road{ext}"
    tmp_power = f"{base}_step2_power{ext}"
    tmp_access = f"{base}_step3_access{ext}"

    # 1. Road network
    print("Assesing road network")
    G_road_imp = road_flood_impact(G_road, flood_raster_path, events_crs=events_crs) # add other param if needed
    road_disruption(G_road, G_road_imp, polygons_path, CRS, tmp_road)

    # 2. Power network
    print("Done. \n Assesing power network")
    G_power_imp = pnet_flood_impact(G_power, flood_raster_path, thresholds_elec, events_crs=events_crs)
    # chain: read the road-step output so columns accumulate
    pservice_disruption(tmp_road, G_power, G_power_imp, CRS, tmp_power)

    # 3. Water network (direct flooding + power interdependency)
    print("Done. \n Assesing water network")
    wn_imp = wnet_flood_impact(inp_file, flood_raster_path, thresholds_water)
    wn_imp = apply_power_dependency_to_water(wn_imp, G_power_imp, pump_power_map)
    polygons, node_pressures = wservice_disruption(tmp_power, wn_imp, output_path)

    # 4. CI facility (e.g. hospital)
    facility_operational = None
    if facility_dependencies is not None:
        facility_operational = apply_dependencies_to_facility(node_pressures, G_power_imp, facility_dependencies)
        print(f"CI Facility operational: {facility_operational}")

    service_cols = ["road_availability", "power_availability", "water_availability"]

    if target_node is not None:
        if facility_dependencies is None:
            raise ValueError("facility_dependencies required")
        # 4a. road accessibility of each building to the CI, on the impacted network
        G_access = edge_accessibility(G_road_imp, G_road, target_node,
                                      method=facility_access_method,
                                      time_threshold=facility_time_threshold)
        access_gdf = assign_building_accessibility(output_path, G_access, CRS, tmp_access)

        # 4b. combine: accessible by road AND facility operational
        col_name = f"CI_{target_node}_service"
        polygons[col_name] = ((access_gdf["accessible"].values == 1)
                              & bool(facility_operational)).astype(int)
        service_cols.append(col_name)

    # 4c. how many of the assessed services (0/1 columns above) each building lost
    polygons["No_services_lost"] = (polygons[service_cols] == 0).sum(axis=1)

    # re-save final output with the new column(s)
    safe_for_gpkg(polygons).to_file(output_path, driver="GPKG")

    # 5. Cleanup
    print("CI analysis done.")
    print(f"Final results saved to: {output_path}")
    for f in (tmp_road, tmp_power, tmp_access):
        try:
            os.remove(f)
        except OSError:
            pass

    return polygons, node_pressures, {"road": G_road_imp, "power": G_power_imp, "water": wn_imp}, facility_operational



if __name__ == "__main__":

    # Anonymized inputs, replace with actual data
    
    CRS = 'EPSG:<code>'  # projected CRS in metres
    flood_raster_path = 'data/hazard/flood_depth.tif'
    buildings = 'data/buildings.gpkg'
    output_path = 'results/service_loss.gpkg'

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

    # Run analysis
    polygons_out, pressures, _, _ = run_disruption_analysis(
        CRS, flood_raster_path,
        G, G_power, thresholds_power,
        water_inp, thresholds_water, water_power_dependency,
        buildings, output_path,
        facility_node,
        facility_dependency)