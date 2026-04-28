"""3D torus topology with wrap-around links.

Models a three-dimensional torus network where each node connects to its
six neighbors (±x, ±y, ±z) with wrap-around edges at boundaries. This
topology is used in systems like Google TPU pods and Fujitsu Fugaku.

The torus provides uniform bisection bandwidth and predictable hop counts,
making it well-suited for collective operations with regular communication
patterns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import numpy as np


@dataclass
class TorusConfig:
    """Configuration for a 3D torus topology.

    Attributes:
        dims: Tuple of (x, y, z) dimensions.
        link_bw_gbps: Bandwidth per link in Gbps.
        link_latency_us: Latency per link in microseconds.
        wrap_around: Whether to include wrap-around links (True = torus, False = mesh).
    """

    dims: tuple[int, int, int] = (4, 4, 4)
    link_bw_gbps: float = 200.0
    link_latency_us: float = 0.5
    wrap_around: bool = True


@dataclass
class TorusTopology:
    """A 3D torus topology represented as a networkx graph.

    Attributes:
        graph: The networkx graph with nodes and weighted edges.
        config: The configuration used to build this topology.
        nodes: List of node IDs.
        coords: Mapping from node ID to (x, y, z) coordinates.
    """

    graph: nx.Graph
    config: TorusConfig
    nodes: list[str] = field(default_factory=list)
    coords: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def build_torus(config: Optional[TorusConfig] = None) -> TorusTopology:
    """Build a 3D torus topology.

    Creates a grid of nodes with connections along each axis. If wrap_around
    is True, boundary nodes connect to the opposite side, forming a torus.

    Args:
        config: Torus configuration. Uses defaults if None.

    Returns:
        A TorusTopology with the complete graph and coordinate mapping.

    Raises:
        ValueError: If any dimension is less than 2.
    """
    if config is None:
        config = TorusConfig()

    dx, dy, dz = config.dims
    if min(dx, dy, dz) < 2:
        raise ValueError(f"All dimensions must be >= 2, got {config.dims}")

    graph = nx.Graph()
    nodes: list[str] = []
    coords: dict[str, tuple[int, int, int]] = {}

    # Create nodes
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                name = f"node_{x}_{y}_{z}"
                graph.add_node(name, x=x, y=y, z=z)
                nodes.append(name)
                coords[name] = (x, y, z)

    # Create edges along each axis
    directions = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    dims_list = [dx, dy, dz]

    for name, (x, y, z) in coords.items():
        for axis, (ddx, ddy, ddz) in enumerate(directions):
            nx_coord = x + ddx
            ny_coord = y + ddy
            nz_coord = z + ddz

            # Check boundary
            dim_size = dims_list[axis]
            coord_val = [x, y, z][axis]

            if coord_val + 1 < dim_size:
                # Regular neighbor
                neighbor = f"node_{nx_coord}_{ny_coord}_{nz_coord}"
                if not graph.has_edge(name, neighbor):
                    graph.add_edge(
                        name, neighbor,
                        bw_gbps=config.link_bw_gbps,
                        latency_us=config.link_latency_us,
                        link_type="torus",
                        wrap=False,
                    )
            elif config.wrap_around:
                # Wrap-around link
                wrap_coord = [x, y, z]
                wrap_coord[axis] = 0
                neighbor = f"node_{wrap_coord[0]}_{wrap_coord[1]}_{wrap_coord[2]}"
                if not graph.has_edge(name, neighbor):
                    graph.add_edge(
                        name, neighbor,
                        bw_gbps=config.link_bw_gbps,
                        latency_us=config.link_latency_us,
                        link_type="torus",
                        wrap=True,
                    )

    return TorusTopology(graph=graph, config=config, nodes=nodes, coords=coords)


def manhattan_distance(
    topology: TorusTopology, src: str, dst: str
) -> int:
    """Compute the minimum Manhattan distance on the torus.

    On a torus, the distance along each axis is the minimum of the direct
    distance and the wrap-around distance.

    Args:
        topology: The torus topology.
        src: Source node ID.
        dst: Destination node ID.

    Returns:
        Minimum Manhattan distance (sum of per-axis minimum distances).
    """
    sx, sy, sz = topology.coords[src]
    dx_coord, dy_coord, dz_coord = topology.coords[dst]
    dims = topology.config.dims

    def axis_dist(a: int, b: int, size: int) -> int:
        direct = abs(a - b)
        if topology.config.wrap_around:
            return min(direct, size - direct)
        return direct

    return (
        axis_dist(sx, dx_coord, dims[0])
        + axis_dist(sy, dy_coord, dims[1])
        + axis_dist(sz, dz_coord, dims[2])
    )


def get_diameter(topology: TorusTopology) -> int:
    """Compute the network diameter (maximum shortest path length).

    Args:
        topology: The torus topology.

    Returns:
        The diameter of the network in hops.
    """
    return nx.diameter(topology.graph)


def get_average_hop_count(topology: TorusTopology, sample_size: int = 200) -> float:
    """Estimate the average hop count between random node pairs.

    Args:
        topology: The torus topology.
        sample_size: Number of random pairs to sample.

    Returns:
        Estimated average shortest path length.
    """
    rng = np.random.default_rng(42)
    total_hops = 0
    n = len(topology.nodes)

    for _ in range(sample_size):
        i, j = rng.choice(n, size=2, replace=False)
        src, dst = topology.nodes[i], topology.nodes[j]
        total_hops += nx.shortest_path_length(topology.graph, src, dst)

    return total_hops / sample_size


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a 3D torus topology")
    parser.add_argument("--dims", type=int, nargs=3, default=[4, 4, 4],
                        help="Torus dimensions (x y z)")
    parser.add_argument("--bw", type=float, default=200.0, help="Link bandwidth Gbps")
    parser.add_argument("--no-wrap", action="store_true", help="Disable wrap-around")
    args = parser.parse_args()

    cfg = TorusConfig(
        dims=tuple(args.dims),  # type: ignore[arg-type]
        link_bw_gbps=args.bw,
        wrap_around=not args.no_wrap,
    )
    topo = build_torus(cfg)

    kind = "torus" if cfg.wrap_around else "mesh"
    print(f"3D {kind} {cfg.dims[0]}x{cfg.dims[1]}x{cfg.dims[2]}")
    print(f"  Nodes:       {len(topo.nodes)}")
    print(f"  Edges:       {topo.graph.number_of_edges()}")
    print(f"  Diameter:    {get_diameter(topo)} hops")
    print(f"  Avg hops:    {get_average_hop_count(topo):.2f}")

    if len(topo.nodes) >= 2:
        src, dst = topo.nodes[0], topo.nodes[-1]
        dist = manhattan_distance(topo, src, dst)
        print(f"  {src} -> {dst}: Manhattan distance = {dist}")
