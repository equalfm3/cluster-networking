"""K-ary fat-tree topology generator.

Implements the Al-Fares et al. fat-tree topology used in modern data center
networks. A k-ary fat-tree has k pods, each with k/2 edge switches and k/2
aggregation switches, plus (k/2)^2 core switches. This provides full
bisection bandwidth between any pair of hosts.

Reference:
    Al-Fares et al., "A Scalable, Commodity Data Center Network Architecture"
    (SIGCOMM 2008)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import networkx as nx


@dataclass
class FatTreeConfig:
    """Configuration for a k-ary fat-tree topology.

    Attributes:
        k: Number of ports per switch (must be even). Determines the scale:
            k pods, (k/2)^2 core switches, k^3/4 total hosts.
        host_bw_gbps: Bandwidth per host link in Gbps.
        switch_bw_gbps: Bandwidth per switch-to-switch link in Gbps.
        host_latency_us: Latency per host-to-edge link in microseconds.
        switch_latency_us: Latency per switch-to-switch link in microseconds.
    """

    k: int = 4
    host_bw_gbps: float = 100.0
    switch_bw_gbps: float = 100.0
    host_latency_us: float = 1.0
    switch_latency_us: float = 0.5


@dataclass
class FatTreeTopology:
    """A k-ary fat-tree topology represented as a networkx graph.

    Attributes:
        graph: The networkx graph with nodes and weighted edges.
        config: The configuration used to build this topology.
        core_switches: List of core switch node IDs.
        agg_switches: List of aggregation switch node IDs.
        edge_switches: List of edge switch node IDs.
        hosts: List of host (GPU) node IDs.
    """

    graph: nx.Graph
    config: FatTreeConfig
    core_switches: list[str] = field(default_factory=list)
    agg_switches: list[str] = field(default_factory=list)
    edge_switches: list[str] = field(default_factory=list)
    hosts: list[str] = field(default_factory=list)


def build_fat_tree(config: Optional[FatTreeConfig] = None) -> FatTreeTopology:
    """Build a k-ary fat-tree topology.

    Creates a three-tier Clos network with core, aggregation, and edge layers.
    Each host connects to one edge switch. Edge switches connect to aggregation
    switches within the same pod. Aggregation switches connect to core switches
    across pods.

    Args:
        config: Fat-tree configuration. Uses defaults if None.

    Returns:
        A FatTreeTopology with the complete graph and node lists.

    Raises:
        ValueError: If k is not even or is less than 2.
    """
    if config is None:
        config = FatTreeConfig()

    k = config.k
    if k < 2 or k % 2 != 0:
        raise ValueError(f"k must be even and >= 2, got {k}")

    graph = nx.Graph()
    core_switches: list[str] = []
    agg_switches: list[str] = []
    edge_switches: list[str] = []
    hosts: list[str] = []

    half_k = k // 2

    # Create core switches: (k/2)^2 total
    for i in range(half_k):
        for j in range(half_k):
            name = f"core_{i}_{j}"
            graph.add_node(name, layer="core", pod=-1)
            core_switches.append(name)

    # Create pods
    for pod in range(k):
        # Aggregation switches: k/2 per pod
        for a in range(half_k):
            agg_name = f"agg_{pod}_{a}"
            graph.add_node(agg_name, layer="aggregation", pod=pod)
            agg_switches.append(agg_name)

            # Connect aggregation switch to core switches
            for j in range(half_k):
                core_name = f"core_{a}_{j}"
                graph.add_edge(
                    agg_name, core_name,
                    bw_gbps=config.switch_bw_gbps,
                    latency_us=config.switch_latency_us,
                    link_type="agg_core",
                )

        # Edge switches: k/2 per pod
        for e in range(half_k):
            edge_name = f"edge_{pod}_{e}"
            graph.add_node(edge_name, layer="edge", pod=pod)
            edge_switches.append(edge_name)

            # Connect edge switch to all aggregation switches in same pod
            for a in range(half_k):
                agg_name = f"agg_{pod}_{a}"
                graph.add_edge(
                    edge_name, agg_name,
                    bw_gbps=config.switch_bw_gbps,
                    latency_us=config.switch_latency_us,
                    link_type="edge_agg",
                )

            # Hosts: k/2 per edge switch
            for h in range(half_k):
                host_name = f"host_{pod}_{e}_{h}"
                graph.add_node(host_name, layer="host", pod=pod)
                hosts.append(host_name)
                graph.add_edge(
                    host_name, edge_name,
                    bw_gbps=config.host_bw_gbps,
                    latency_us=config.host_latency_us,
                    link_type="host_edge",
                )

    return FatTreeTopology(
        graph=graph,
        config=config,
        core_switches=core_switches,
        agg_switches=agg_switches,
        edge_switches=edge_switches,
        hosts=hosts,
    )


def get_hop_count(topology: FatTreeTopology, src: str, dst: str) -> int:
    """Compute the hop count between two nodes in the fat-tree.

    Args:
        topology: The fat-tree topology.
        src: Source node ID.
        dst: Destination node ID.

    Returns:
        Number of hops on the shortest path.
    """
    return nx.shortest_path_length(topology.graph, src, dst)


def get_bisection_bandwidth(topology: FatTreeTopology) -> float:
    """Compute the bisection bandwidth of the fat-tree in Gbps.

    A k-ary fat-tree provides full bisection bandwidth of k^3/4 * host_bw.

    Args:
        topology: The fat-tree topology.

    Returns:
        Bisection bandwidth in Gbps.
    """
    k = topology.config.k
    num_hosts = (k ** 3) // 4
    return (num_hosts / 2) * topology.config.host_bw_gbps


def get_path_bandwidth(topology: FatTreeTopology, src: str, dst: str) -> float:
    """Compute the bottleneck bandwidth along the shortest path.

    Args:
        topology: The fat-tree topology.
        src: Source node ID.
        dst: Destination node ID.

    Returns:
        Minimum bandwidth along the path in Gbps.
    """
    path = nx.shortest_path(topology.graph, src, dst)
    min_bw = float("inf")
    for i in range(len(path) - 1):
        edge_data = topology.graph[path[i]][path[i + 1]]
        min_bw = min(min_bw, edge_data["bw_gbps"])
    return min_bw


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a fat-tree topology")
    parser.add_argument("--k", type=int, default=4, help="Fat-tree parameter k")
    parser.add_argument("--bw", type=float, default=100.0, help="Link bandwidth Gbps")
    args = parser.parse_args()

    cfg = FatTreeConfig(k=args.k, host_bw_gbps=args.bw, switch_bw_gbps=args.bw)
    topo = build_fat_tree(cfg)

    print(f"Fat-tree k={args.k}")
    print(f"  Core switches:  {len(topo.core_switches)}")
    print(f"  Agg switches:   {len(topo.agg_switches)}")
    print(f"  Edge switches:  {len(topo.edge_switches)}")
    print(f"  Hosts (GPUs):   {len(topo.hosts)}")
    print(f"  Total nodes:    {topo.graph.number_of_nodes()}")
    print(f"  Total edges:    {topo.graph.number_of_edges()}")
    print(f"  Bisection BW:   {get_bisection_bandwidth(topo):.0f} Gbps")

    if len(topo.hosts) >= 2:
        h0, h1 = topo.hosts[0], topo.hosts[-1]
        hops = get_hop_count(topo, h0, h1)
        bw = get_path_bandwidth(topo, h0, h1)
        print(f"  {h0} -> {h1}: {hops} hops, {bw:.0f} Gbps bottleneck")
