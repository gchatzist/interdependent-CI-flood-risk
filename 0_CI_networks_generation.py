import os
import osmnx as ox
import networkx as nx
import geopandas as gpd
from shapely.geometry import shape
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
import wntr
from collections import defaultdict
import rasterio

# Functions for virtual CI network data creation. Replace with actual CI data.

# ==========================================================
# --- 1. Functions for road network creation ---
# ==========================================================

def import_road_network(user_CRS, area_type, place, network_type='drive',
                        save=False, export=False, export_path=None):
    """
    user_CRS: str or CRS. CRS to use for projections. (e.g. 'EPSG:27700')

    area_type : str
        'place' or 'polygon'

    place : str or shapely.geometry.Polygon
        If area_type == 'place': string (Nominatim geocoded place, e.g. "Town, County, England, United Kingdom")
        If area_type == 'polygon': string path of .shp of polygon

    network_type : str
        Type of network: {“all”, “all_public”, “bike”, “drive”, “drive_service”, “walk”}

    save : bool
        If True, save the graph as GraphML for later reuse

    export : bool
        If True, export .gpkg of network

    export_path : str, optional
        Directory where files will be saved

    Returns
    -------
    G : networkx.MultiDiGraph
        The road network graph
    """

    os.makedirs(export_path, exist_ok=True)

    # Download graph
    if area_type == 'place':
        print(f"Downloading road network for place: {place}")
        G = ox.graph_from_place(place, network_type=network_type)

    elif area_type == 'polygon':
        # Make shapely polygon
        gdf = gpd.read_file(place)
        polygon = gdf.geometry.iloc[0]
        shapely_polygon = shape(polygon)

        print("Downloading road network for custom polygon")
        G = ox.graph_from_polygon(shapely_polygon, network_type=network_type)

    G = ox.projection.project_graph(G, to_crs=user_CRS)

    # Save graph for later use
    if save:
        graphml_path = os.path.join(export_path, "road_network.graphml")
        ox.save_graphml(G, graphml_path)
        print(f"Graph saved to: {graphml_path}")

    # Export to gpkg
    if export:
        gpkg_path = os.path.join(export_path, "road_network.gpkg")
        ox.io.save_graph_geopackage(G, gpkg_path)
        print(f"Gpkg saved to: {gpkg_path}")

    return G

def add_speed_limits_travel_times(G):
    """
    G: Osmnx MultiDiGraph of road network

    Returns
    ---
    G: osmnx MultiDiGraph with speed_kph attribute (km/h) and travel_time attribute (sec)
    """

    G = ox.routing.add_edge_speeds(G)
    G = ox.routing.add_edge_travel_times(G)

    return G

def create_CI_facility_node(G, CI_geom_path, user_CRS, method="buffer",
                            buffer_dist=115, manual_nodes=None):
    """
    Adds a CI facility (node) and connects it to the road graph for subsequent analysis. The method
    to connect is either buffer or manual.

    G: networkX MultiDiGraph
    CI_geom_path: Path to geoJSON file (point or polygon) containing the CI.
    user_CRS: str or CRS. CRS to use for projections. (e.g. 'EPSG:27700')
    method: str
        "buffer" for snapping to nodes within a certain buffer
        "manual" for snapping to predetermined nodes
    manual_nodes: list of node IDs. Use graph plot with node IDs (osmid) to find them or GIS viewer of gpkg file of network.

    Returns
    -------
    G_ext: networkx MultiDiGraph
    CI_node_id
    """

    # Projections

    G_proj = ox.projection.project_graph(G, to_crs=user_CRS)
    nodes, edges = ox.convert.graph_to_gdfs(G_proj)

    CI_gdf = gpd.read_file(CI_geom_path)
    if CI_gdf.crs is None:
        raise ValueError("CI file has no CRS defined")
    CI_gdf = CI_gdf.to_crs(user_CRS)
    CI_geom = CI_gdf.geometry.iloc[0]

    # creating CI node at centroid
    centroid = CI_geom.centroid
    CI_node_id = max(G_proj.nodes) + 1
    G_ext = G_proj.copy()

    G_ext.add_node(CI_node_id, x=centroid.x, y=centroid.y, geometry=centroid)

    # Snap to nodes in existing network
    if method == "buffer":
        buffer_geom = CI_geom.buffer(buffer_dist)
        candidate_nodes = nodes[nodes.geometry.within(buffer_geom)].index.tolist()
        # If buffer is empty, snapping to nearest node
        if not candidate_nodes:
            nearest = ox.distance.nearest_nodes(G_ext, centroid.x, centroid.y)
            candidate_nodes = [nearest]
            print(f"No nodes within buffer distance. Snapping to single nearest node: {nearest}")

    elif method == "manual":
        if manual_nodes is None:
            raise ValueError("manual_nodes not provided")
        candidate_nodes = manual_nodes
        for node in candidate_nodes:
            if not G_ext.has_node(node):
                raise ValueError(f"Node {node} not in graph. Check name")

    else:
        raise ValueError("invalid method. use buffer or manual")

    print(f"Snapping CI to {len(candidate_nodes)} nodes")

    # adding zero-cost edges
    for node in candidate_nodes:
        #forward
        G_ext.add_edge(CI_node_id, node, length=0.01, travel_time=0, speed_kph=999)
        # backward
        G_ext.add_edge(node, CI_node_id, length=0.01, travel_time=0, speed_kph=999)

    return G_ext, CI_node_id

# ==========================================================
# --- 2. Functions for synthetic power network creation ---
# ==========================================================

def radialize_graph(G, user_CRS, source_node, export_path):
    """
    Creates a radial (undirected) network using the
    road network topology as a basis and a shortest-path tree rooted at the
    main substation. Edge weights are taken from the 'length' attribute.

    param:
    G: ox.multidigraph of the road network
    user_CRS: str or CRS. CRS to use for projections. (e.g. 'EPSG:27700')
    source_node: main substation point in correct (same as user_CRS) projection.
    export_path: str where to save graph and .gpkg

    returns:
    D: radial (tree) graph of the power network topology
    """
    G_proj = ox.projection.project_graph(G, to_crs=user_CRS)
    source_point = ox.distance.nearest_nodes(G_proj, X=source_node[0], Y=source_node[1])
    G_u = ox.convert.to_undirected(G_proj)

    # Compute shortest-path tree predecessors
    pred, dist = nx.dijkstra_predecessor_and_distance(G_u, source=source_point, weight="length")
    tree_edges = []
    for child, parents in pred.items():
        # Root node has no predecessor
        if not parents:
            continue
        parent = parents[0]
        # Handle possible parallel edges
        edge_dict = G_u.get_edge_data(parent, child)
        if edge_dict is None:
            edge_dict = G_u.get_edge_data(child, parent)
        # Select shortest parallel edge
        best_key = min(edge_dict, key=lambda k: edge_dict[k].get("length", float("inf")))
        tree_edges.append((parent, child, best_key))

    # Create shortest-path tree subgraph
    D = G_u.edge_subgraph(tree_edges).copy()
    D.graph.update(G_u.graph)  # carry over OSMnx graph-level metadata (crs, etc.)

    DROP_NODE_ATTRS = {"street_count", "highway"}

    for n, data in D.nodes(data=True):
        for attr in [a for a in data if a in DROP_NODE_ATTRS]:
            del data[attr]

    KEEP_EDGE_ATTRS = {"osmid", "length", "geometry"}

    for u, v, k, data in D.edges(keys=True, data=True):
        for attr in [a for a in data if a not in KEEP_EDGE_ATTRS]:
            del data[attr]

    print("Radial graph created. Plotting...")
    ox.plot_graph(D)

    # Save graph for later use
    graphml_path = os.path.join(export_path, "pnet_topology.graphml")
    ox.save_graphml(D, graphml_path)
    print(f"Power network topology saved to: {graphml_path}")

    # Export gpkg
    gpkg_path = os.path.join(export_path, "pnet_topology.gpkg")
    ox.save_graph_geopackage(D, gpkg_path)
    print(f"Power network topology saved to: {gpkg_path}")

    return D

def add_components(user_CRS, G, transformers_gpkg_path, substation_point):
    """
    Adds component types to the graph for later use.

    param:
    user_CRS: str or CRS. CRS to use for projections. (e.g. 'EPSG:27700')
    G: ox.multidigraph of the radialized power network
    substation_point: main substation point in correct (same as user_CRS) projection.
    transformers_gpkg_path: str where the gpkg containing the transformer points is.

    returns:
    G: MultiGraph, with additional asset_type attribute
    """
    G_proj = ox.projection.project_graph(G, to_crs=user_CRS)

    gdf_transformers = gpd.read_file(transformers_gpkg_path)
    gdf_transformers = gdf_transformers.to_crs(user_CRS)
    gdf_transformers = gdf_transformers[gdf_transformers.geometry.type == "Point"]

    # adding transformers
    for idx, row in gdf_transformers.iterrows():
        trans_id = row["Transformer_id"]
        geom = row["geometry"]
        # find the nearest existing node ID in the graph
        nearest_node_id = ox.distance.nearest_nodes(G_proj, X=geom.x, Y=geom.y)
        G_proj.nodes[nearest_node_id]["asset_type"] = "transformer"
        G_proj.nodes[nearest_node_id]["transformer_id"] = trans_id

    # Adding the Main Substation
    sub_x, sub_y = substation_point
    nearest_sub_node_id = ox.distance.nearest_nodes(G_proj, X=sub_x, Y=sub_y)
    G_proj.nodes[nearest_sub_node_id]["asset_type"] = "substation"

    # adding component attributes
    for node, data in G_proj.nodes(data=True):
        if "asset_type" not in data:
            data["asset_type"] = "pole"

    for u, v, k, data in G_proj.edges(keys=True, data=True):
        data["asset_type"] = "secondary line"

    return G_proj

def add_direction_service(G):
    """
    Convert an undirected power-network graph into a directed graph
    where energy flows outward from transformers. Service areas are partitioned
    via a network Voronoi diagram (by shortest-path distance on the ``weight`` attribute).
    Edges inside the same Voronoi cell are then directed away from the transformer

    param:
    G : osmnx power network graph with components. Required node attribute asset_type,
    expected edge attributes asset_type ('secondary line'), length.

    returns:
    DG: Directed graph
    meta : dict with keys:
        ``voronoi_regions``  – ``{node: transformer_node}`` mapping.
        ``dist_to_source``   – ``{node: float}`` distance mapping.
        ``boundary_edges``   – list of ``(u, v)`` edges that crossed
            Voronoi boundaries and were excluded.
    """
    G_und: nx.Graph = nx.Graph(G)

    # 1. Locate transformer nodes
    transformers: list = [n for n, d in G_und.nodes(data=True) if d.get("asset_type") == "transformer"]
    if not transformers:
        raise ValueError("No nodes with asset_type='transformer' found in G.")

    # 2. Network Voronoi  —  multi-source Dijkstra.
    weight_col = "length"
    dist: dict[object, float] = nx.multi_source_dijkstra_path_length(
        G_und, sources=transformers, weight=weight_col)

    voronoi_cells = nx.voronoi_cells(G_und, transformers, weight=weight_col)

    # Flatten the cells dict {transformer: {nodes}} into an owner map {node: transformer}
    owner: dict[object, object] = {n: None for n in G_und.nodes()}
    for t_node, cell_nodes in voronoi_cells.items():
        for node in cell_nodes:
            owner[node] = t_node

    # Account for any completely isolated nodes that multi_source_dijkstra missed
    for n in G_und.nodes():
        if n not in dist:
            dist[n] = float("inf")

    # Warn about isolated nodes unreachable from any transformer.
    unreachable = [n for n, d in dist.items() if d == float("inf")]
    if unreachable:
        warnings.warn(f"{len(unreachable)} node(s) are unreachable from any transformer and will appear as isolated nodes in the directed graph.", stacklevel=2)

    # 3.  Construct the directed graph.
    DG = nx.MultiDiGraph(G)
    DG.clear_edges()

    # Update all nodes with newly computed Voronoi metadata in place
    for n in DG.nodes():
        DG.nodes[n]["voronoi_source"] = owner[n]
        DG.nodes[n]["dist_to_source"] = dist[n]

    # Direct each edge:
    #   • Same Voronoi cell  →  closer-to-transformer → farther (outward flow)
    #   • Cross-region edge  →  excluded (prevents transformer ↔ transformer paths)
    boundary_edges: list[tuple] = []
    for u, v, data in G_und.edges(data=True):
        src_u, src_v = owner[u], owner[v]
        if src_u is None or src_v is None:
            continue  # skip edges near unreachable nodes
        if src_u != src_v:
            boundary_edges.append((u, v))  # cross-region → excluded
            continue
        # Same cell: point the edge outward (away from the transformer).
        # Tie (dist_u == dist_v) defaults to u → v; rare in practice.
        if dist[u] <= dist[v]:
            DG.add_edge(u, v, **data)
        else:
            DG.add_edge(v, u, **data)

    meta = {"voronoi_regions": owner, "dist_to_source": dist, "boundary_edges": boundary_edges}

    return DG, meta

def add_primary_feeders(G_topology, G_sub, export_path):
    """
    Adds primary power lines to the directed secondary lines forest graph.
    If a path to a downstream transformer intersects an upstream transformer node,
    a "pole" node is created at that exact location to act as a physical bypass.

    param:
    G_topology : nx.MultiGraph or nx.Graph the radial tree topology of the network.
    G_sub : nx.MultiDiGraph the directed secondary lines network forest.

    returns:
    G_combined : nx.MultiDiGraph the final combined directed graph containing primary lines and secondary lines.
    """

    G_combined = G_sub.copy()
    G_topo_undirected = nx.Graph(G_topology)
    G_combined.graph.update(G_topology.graph)  # ← inherit OSMnx metadata from topology

    # find substation
    substation_nodes = [n for n, d in G_combined.nodes(data=True) if d.get("asset_type") == "substation"]
    if not substation_nodes:
        raise ValueError("No node with asset_type='substation' found")
    substation = substation_nodes[0]

    # find transformers
    transformers = [n for n, d in G_combined.nodes(data=True) if d.get("asset_type") == "transformer"]
    if not transformers:
        raise ValueError("No transformer nodes found")

    # trace a primary feeder path to each transformer
    bypass_map: dict[str, object] = {}

    for target_transformer in transformers:
        if target_transformer == substation:
            continue
        try:
            raw_path = nx.shortest_path(G_topo_undirected, source=substation,
                                        target=target_transformer, weight="length")
        except nx.NetworkXNoPath:
            warnings.warn(f"No path found between substation and transformer {target_transformer}.")
            continue

        # Replace intermediate transformers with bypass poles
        actual_path = []
        for node in raw_path:
            is_intermediate_transformer = (
                node != substation
                and node != target_transformer
                and node in G_sub
                and G_sub.nodes[node].get("asset_type") == "transformer")

            if is_intermediate_transformer:
                bypass_id = f"{node}_pole_bypass"
                actual_path.append(bypass_id)

                if not G_combined.has_node(bypass_id):
                    orig_x = G_sub.nodes[node].get("x")
                    orig_y = G_sub.nodes[node].get("y")
                    G_combined.add_node(bypass_id, asset_type="pole", x=orig_x, y=orig_y, is_bypass=True)
                    bypass_map[bypass_id] = node
                    warnings.warn(f"Bypass pole '{bypass_id}' created at transformer '{node}' location ({orig_x}, {orig_y}).",
                        category=RuntimeWarning,
                        stacklevel=2)
            else:
                actual_path.append(node)

        # Add directed primary feeder line edges along the resolved path
        for i in range(len(actual_path) - 1):
            u, v = actual_path[i], actual_path[i + 1]
            lookup_u = bypass_map.get(u, u)
            lookup_v = bypass_map.get(v, v)
            edge_data = G_topo_undirected.get_edge_data(lookup_u, lookup_v)
            base_attrs = edge_data.copy() if edge_data is not None else {}  # ← simplified
            base_attrs["asset_type"] = "primary line"
            G_combined.add_edge(u, v, **base_attrs)

    bypass_remap = {}
    counter = -1
    for node in list(G_combined.nodes()):
        if isinstance(node, str) and "_pole_bypass" in node:
            bypass_remap[node] = counter
            counter -= 1

    G_combined = nx.relabel_nodes(G_combined, bypass_remap)
    G_combined.graph.update(G_topology.graph)

    # Save graph for later use
    graphml_path = os.path.join(export_path, "pnet_full.graphml")
    ox.save_graphml(G_combined, graphml_path)
    print(f"Power network topology saved to: {graphml_path}")

    # Export gpkg
    gpkg_path = os.path.join(export_path, "pnet_full.gpkg")
    ox.save_graph_geopackage(G_combined, gpkg_path)
    print(f"Power network topology saved to: {gpkg_path}")

    return G_combined

# Helper function
def plot_voronoi_service_areas(G, meta, figsize=(14, 14), bgcolor="white", colormap="tab10", node_size=12,
                               transformer_size=200, edge_linewidth=1.2, boundary_color="#cccccc",
                               save_path=None, show=True):
    """
    Plot an OSMnx power-network graph with nodes and edges coloured by
    Voronoi service area (i.e. which transformer serves them).

    Uses ``ox.plot_graph`` directly, so the output respects whatever CRS
    the graph carries (geographic or projected).

    Parameters
    ----------
    G : nx.MultiDiGraph | nx.Graph
        The original OSMnx graph — used for projection-aware rendering.
        Pass the same graph that was used in ``build_directed_power_network``.
    meta : dict
        The ``meta`` dict returned by ``build_directed_power_network``.
        Must contain the ``'voronoi_regions'`` key.
    figsize : tuple, optional
        Figure size in inches.
    bgcolor : str, optional
        Background colour of the plot.  ``'white'`` works well for print;
        ``'#111111'`` for a dark-map style.
    colormap : str, optional
        Matplotlib colormap used for service-area colours.
        ``'tab10'`` for ≤10 transformers, ``'tab20'`` for up to 20.
    node_size : int, optional
        Marker size for pole / substation nodes.
    transformer_size : int, optional
        Marker size for transformer nodes (drawn larger for emphasis).
    edge_linewidth : float, optional
        Width of drawn edge lines.
    boundary_color : str, optional
        Colour applied to cross-region boundary edges (those excluded from
        the directed graph). Useful to show the full network topology while
        still communicating the service-area splits.
    save_path : str | None, optional
        If given, save the figure to this path (e.g. ``"map.png"``).
    show : bool, optional
        Whether to call ``plt.show()``.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """

    voronoi_regions = meta["voronoi_regions"]

    # ── 1.  Assign one colour per transformer ─────────────────────────────
    raw_transformers = {t for t in voronoi_regions.values() if t is not None}
    if not raw_transformers:
        raise ValueError("meta['voronoi_regions'] contains no valid sources.")

    transformers = sorted(list(raw_transformers), key=str)

    cmap = plt.get_cmap(colormap, len(transformers))
    transformer_color = {t: cmap(i) for i, t in enumerate(transformers)}
    UNREACHABLE = "#aaaaaa"

    # ── 2.  Per-node colour and size  ─────────────────────────────────────
    # Build lists in G.nodes() iteration order — osmnx matches by position.
    node_colors, node_sizes = [], []
    for n, data in G.nodes(data=True):
        src   = voronoi_regions.get(n)
        color = transformer_color.get(src, UNREACHABLE)
        node_colors.append(color)
        node_sizes.append(
            transformer_size if data.get("asset_type") == "transformer"
            else node_size
        )

    # ── 3.  Per-edge colour  ──────────────────────────────────────────────
    # Build list in G.edges() iteration order — same reasoning as above.
    # Cross-region edges (boundary) get a neutral colour to show connectivity
    # without implying service-area membership.
    edge_colors = []
    edge_iter = G.edges(keys=True) if G.is_multigraph() else G.edges()
    for u, v, *_ in edge_iter:
        src_u = voronoi_regions.get(u)
        src_v = voronoi_regions.get(v)
        if src_u is not None and src_u == src_v:
            edge_colors.append(transformer_color[src_u])
        else:
            edge_colors.append(boundary_color)  # boundary or unreachable

    # ── 4.  Plot  (ox.plot_graph handles CRS / projection internally)  ────
    fig, ax = ox.plot_graph(
        G,
        figsize=figsize,
        bgcolor=bgcolor,
        node_color=node_colors,
        node_size=node_sizes,
        edge_color=edge_colors,
        edge_linewidth=edge_linewidth,
        show=False,
        close=False,
    )

    # ── 5.  Legend  ───────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(
            facecolor=transformer_color[t],
            edgecolor="black",
            linewidth=0.5,
            label=f"Transformer {t}",
        )
        for t in transformers
    ]
    # Add a swatch for boundary edges so the reader knows what grey means
    handles.append(
        mpatches.Patch(
            facecolor=boundary_color,
            edgecolor="black",
            linewidth=0.5,
            label="Boundary / unassigned",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=7,
        title="Service areas",
        title_fontsize=8,
        framealpha=0.9,
        edgecolor="#888888",
    )

    ax.set_title("Power Network — Voronoi Service Areas", fontsize=13, pad=10)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    return fig, ax

# ==========================================================
# --- 3. Functions for synthetic water network creation ---
# ==========================================================

# Further post-processing and network design/ pipe-sizeing in EPANET required

def epanet_topology(G, buildings_path, tot_pop, demand_per_capita, user_crs,
                    dtm_raster, source_node=None, tot_head=None):
    """
    Builds a synthetic water network topology with demands at the nodes, from an ox road network graph.
    Node demand = Edge demand / 2. Edge demand calculated with ox.nearest edge (snapping buildings).
    Manual modifications needed afterwards.

    param:
    G : nx.MultiDiGraph road network graph, used as the pipe network backbone.
    buildings_path : path to building polygons GeoPackage.
    tot_pop : int total population.
    demand_per_capita : float water demand in liters per day per person.
    user_crs : str or CRS for projection (e.g. 'EPSG:27700').
    dtm_raster: raster DTM to get elevation of nodes from.
    source_node : int, or (x, y) tuple, OSMnx node ID or coords to create reservoir. In Correct CRS!
    tot_head: float total reservoir head (m)
    entry point. If None, no reservoir is added — attach one manually later.

    returns:
    wn : wntr.network.WaterNetworkModel EPANET network model.
    Note: Diameters in m will be changed later, roughness per Hazen Williams
    """

    # correct projections
    G_proj = ox.projection.project_graph(G, to_crs=user_crs)
    G_und = ox.convert.to_undirected(G_proj)
    buildings = gpd.read_file(buildings_path).to_crs(user_crs)
    n_buildings = len(buildings)
    if n_buildings == 0:
        raise ValueError("No buildings found in the GeoPackage.")


    # m³/s
    m3s_per_capita = demand_per_capita / 86_400 / 1000
    building_demand = m3s_per_capita * (tot_pop / n_buildings)
    buildings["demand"] = building_demand

    # snap buildings to nearest edge
    centroids = buildings.geometry.centroid
    nearest = ox.distance.nearest_edges(G_und, X=centroids.x.values, Y=centroids.y.values)
    buildings["snapped_edge"] = [tuple(e) for e in nearest]

    # assigning demand
    node_demand = defaultdict(float)
    for _, row in buildings.iterrows():
        u, v, _ = row["snapped_edge"]
        half = row["demand"] / 2
        node_demand[u] += half
        node_demand[v] += half

    # fetch elevations from dtm raster
    node_elevation = {}
    with rasterio.open(dtm_raster) as dtm:
        crs = dtm.crs
        if crs != user_crs:
            raise ValueError(f"Raster CRS and user defined CRS not matching. Use the raster crs:{crs}")
        nodata = dtm.nodata
        for node, data in G_und.nodes(data=True):
            x, y = data.get("x"), data.get("y")
            elev = float(next(dtm.sample([(x, y)]))[0])
            if nodata is not None and elev == nodata:
                elev = 0.0
            node_elevation[node] = elev

    # build epanet model
    wn = wntr.network.WaterNetworkModel()
    wn.options.hydraulic.inpfile_units = 'LPS'

    # Junctions
    for node, data in G_und.nodes(data=True):
        wn.add_junction(name = str(node), base_demand = node_demand.get(node, 0.0),
                        elevation = node_elevation.get(node, 0.0), coordinates = (data.get("x", 0.0), data.get("y", 0.0)))

    # Pipes
    for u, v, key, data in G_und.edges(keys=True, data=True):
        if u == v:
            continue  # skip self-loop edges of osmnx graph
        pipe_name = f"pipe_{u}_{v}_{key}"
        wn.add_pipe(name = pipe_name, start_node_name = str(u), end_node_name   = str(v),
                    length = data.get("length", 1.0), diameter = 0.3, roughness = 100, minor_loss = 0.0)

    # reservoir
    if source_node is not None:
        if isinstance(source_node, int):
            source_node_id = source_node
            if source_node_id not in G_und.nodes:
                raise ValueError(f"Source node ID {source_node_id} not found in graph.")
            src_data = G_und.nodes[source_node_id]
            wn.add_reservoir(name = "reservoir", base_head = tot_head, coordinates = (src_data.get("x", 0.0), src_data.get("y", 0.0)))
            wn.add_pipe(name = "pipe_reservoir_inlet", start_node_name = "reservoir", end_node_name = str(source_node_id),
                        length = 1, diameter = 0.3, roughness = 100)
        elif isinstance(source_node, (list,tuple)) and len(source_node) == 2:
            nearest_node = ox.distance.nearest_nodes(G_und, X=source_node[0], Y=source_node[1])
            wn.add_reservoir(name = "reservoir", base_head = tot_head, coordinates = (source_node[0], source_node[1]))
            wn.add_pipe(name = "pipe_reservoir_inlet", start_node_name = "reservoir", end_node_name = str(nearest_node),
                        length = 1, diameter = 0.3, roughness = 100)

    # summary
    total_demand = sum(node_demand.values())
    zero_demand = sum(1 for n in G_und.nodes() if node_demand.get(n, 0.0) == 0.0)

    print( f"Water network built: Junctions : {wn.num_junctions}\n"
        f"  Pipes             : {wn.num_pipes}\n"
        f"  Total demand      : {total_demand:.4f} (m3/s)\n"
        f"  Zero-demand nodes : {zero_demand} of {G_und.number_of_nodes()}")

    return wn



if __name__ == "__main__":

    # --- User inputs: replace placeholders with your own data ---
    CRS = 'EPSG:27700'
    data_dir = 'data'
    place = 'Town, County, England, United Kingdom'
    facility_path = 'data/facility.geojson'
    facility_access_nodes = [1, 2]    # road node IDs connected to the facility
    substation_point = (0.0, 0.0)     # (easting, northing) in CRS
    reservoir_point = (0.0, 0.0)      # (easting, northing) in CRS
    transformers = 'data/transformers.gpkg'  # needs a 'Transformer_id' column
    buildings = 'data/buildings.gpkg'
    dtm = 'data/dtm.tif'
    total_population = 10000
    demand_per_capita = 140           # litres/person/day
    reservoir_head = 100              # m

    # Road network
    G = import_road_network(CRS, 'place', place, 'drive', export_path=data_dir)
    G = add_speed_limits_travel_times(G)
    G_road, facility_node = create_CI_facility_node(
        G, facility_path, CRS, method="manual", manual_nodes=facility_access_nodes)
    print(f"Facility node ID: {facility_node}")
    ox.save_graphml(G_road, os.path.join(data_dir, "road_network.graphml"))
    ox.io.save_graph_geopackage(G_road, os.path.join(data_dir, "road_network.gpkg"))

    # Power network
    radialize_graph(G_road, CRS, substation_point, data_dir)
    G_topology = ox.io.load_graphml(os.path.join(data_dir, "pnet_topology.graphml"))
    G_topology = add_components(CRS, G_topology, transformers, substation_point)
    DG, meta = add_direction_service(G_topology)
    plot_voronoi_service_areas(DG, meta)
    add_primary_feeders(G_topology, DG, data_dir)  # saves pnet_full.graphml

    # Water network
    wn = epanet_topology(G_road, buildings, total_population, demand_per_capita,
                         CRS, dtm, reservoir_point, reservoir_head)
    wntr.network.write_inpfile(wn, os.path.join(data_dir, "water_network.inp"))