"""Unified topology builder for multi-level GPU cluster networks.

Combines intra-node (NVLink/NVSwitch/PCIe) and inter-node (fat-tree/torus)
topologies into a single hierarchical network graph. This models real clusters
where GPUs within a node communicate over NVLink while nodes communicate over
InfiniBand or Ethernet.

The builder reads YAML configuration files to construct the full topology,
enabling simulation of realistic cluster architectures like DGX SuperPOD
or cloud GPU clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import yaml

from src.topology.fat_tree import (
    FatTreeConfig,
    build_fat_tree,
)
from src.topology.nvlink import (
    NVLinkConfig,
    NVLinkGeneration,
    build_direct_nvlink_topology,
    build_nvswitch_topology,
    build_pcie_topology,
)
from src.topology.torus import TorusConfig, build_torus


@dataclass
class ClusterConfig:
    """Full cluster configuration combining intra-node and inter-node networks.

    Attributes:
        num_nodes: Number of compute nodes in the cluster.
        gpus_per_node: Number of GPUs per node.
        intra_type: Intra-node topology type (nvswitch, direct, pcie).
        intra_generation: NVLink/PCIe generation string.
        intra_switches: Number of NVSwitches per node.
        inter_type: Inter-node topology type (fat_tree, torus).
        inter_bw_gbps: Inter-node link bandwidth in Gbps.
        inter_latency_us: Inter-node link latency in microseconds.
        fat_tree_k: Fat-tree k parameter (if inter_type is fat_tree).
        torus_dims: Torus dimensions (if inter_type is torus).
    """

    num_nodes: int = 8
    gpus_per_node: int = 8
    intra_type: str = "nvswitch"
    intra_generation: str = "nvlink3"
    intra_switches: int = 6
    inter_type: str = "fat_tree"
    inter_bw_gbps: float = 200.0
    inter_latency_us: float = 1.0
    fat_tree_k: int = 4
    torus_dims: tuple[int, int, int] = (2, 2, 2)


@dataclass
class ClusterTopology:
    """A multi-level cluster topology.

    Attributes:
        graph: The combined networkx graph.
        config: The cluster configuration.
        gpu_nodes: List of all GPU node IDs (globally unique).
        node_to_gpus: Mapping from compute node index to its GPU IDs.
        total_gpus: Total number of GPUs in the cluster.
    """

    graph: nx.Graph
    config: ClusterConfig
    gpu_nodes: list[str] = field(default_factory=list)
    node_to_gpus: dict[int, list[str]] = field(default_factory=dict)
    total_gpus: int = 0


def load_config(config_path: str | Path) -> ClusterConfig:
    """Load cluster configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A ClusterConfig populated from the file.
    """
    with open(config_path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    cluster = raw.get("cluster", raw)
    intra = cluster.get("intra_node", {})
    inter = cluster.get("inter_node", {})

    torus_dims_raw = inter.get("torus_dims", [2, 2, 2])
    torus_dims = tuple(torus_dims_raw) if isinstance(torus_dims_raw, list) else torus_dims_raw

    return ClusterConfig(
        num_nodes=cluster.get("num_nodes", 8),
        gpus_per_node=cluster.get("gpus_per_node", 8),
        intra_type=intra.get("type", "nvswitch"),
        intra_generation=intra.get("generation", "nvlink3"),
        intra_switches=intra.get("num_switches", 6),
        inter_type=inter.get("type", "fat_tree"),
        inter_bw_gbps=inter.get("bw_gbps", 200.0),
        inter_latency_us=inter.get("latency_us", 1.0),
        fat_tree_k=inter.get("fat_tree_k", 4),
        torus_dims=torus_dims,  # type: ignore[arg-type]
    )


def _build_intra_node(
    node_idx: int, config: ClusterConfig
) -> tuple[nx.Graph, list[str]]:
    """Build the intra-node topology for a single compute node.

    Args:
        node_idx: Index of the compute node (for unique naming).
        config: Cluster configuration.

    Returns:
        Tuple of (subgraph, list of GPU node IDs).
    """
    gen_map = {g.value: g for g in NVLinkGeneration}
    generation = gen_map.get(config.intra_generation, NVLinkGeneration.NVLINK3)

    nv_config = NVLinkConfig(
        num_gpus=config.gpus_per_node,
        generation=generation,
        num_switches=config.intra_switches,
    )

    if config.intra_type == "nvswitch":
        topo = build_nvswitch_topology(nv_config)
    elif config.intra_type == "direct":
        topo = build_direct_nvlink_topology(nv_config)
    else:
        topo = build_pcie_topology(nv_config)

    # Rename nodes to be globally unique: node_{idx}_gpu_{g}
    mapping = {}
    gpu_ids: list[str] = []
    for old_name in topo.graph.nodes():
        new_name = f"n{node_idx}_{old_name}"
        mapping[old_name] = new_name
        if topo.graph.nodes[old_name].get("node_type") == "gpu":
            gpu_ids.append(new_name)

    renamed = nx.relabel_nodes(topo.graph, mapping)
    return renamed, gpu_ids


def build_cluster(config: Optional[ClusterConfig] = None) -> ClusterTopology:
    """Build a complete multi-level cluster topology.

    Constructs intra-node topologies for each compute node, then connects
    nodes using the specified inter-node topology (fat-tree or torus).

    Args:
        config: Cluster configuration. Uses defaults if None.

    Returns:
        A ClusterTopology with the full hierarchical graph.
    """
    if config is None:
        config = ClusterConfig()

    combined = nx.Graph()
    all_gpus: list[str] = []
    node_to_gpus: dict[int, list[str]] = {}

    # Build intra-node topologies
    node_representatives: list[str] = []
    for i in range(config.num_nodes):
        subgraph, gpu_ids = _build_intra_node(i, config)
        combined = nx.compose(combined, subgraph)
        all_gpus.extend(gpu_ids)
        node_to_gpus[i] = gpu_ids
        # Use first GPU as the node representative for inter-node links
        node_representatives.append(gpu_ids[0])

    # Build inter-node topology and map to node representatives
    if config.inter_type == "fat_tree":
        ft_config = FatTreeConfig(
            k=config.fat_tree_k,
            host_bw_gbps=config.inter_bw_gbps,
            switch_bw_gbps=config.inter_bw_gbps,
            host_latency_us=config.inter_latency_us,
        )
        ft_topo = build_fat_tree(ft_config)

        # Add switch infrastructure
        for node in ft_topo.graph.nodes():
            layer = ft_topo.graph.nodes[node].get("layer", "")
            if layer in ("core", "aggregation", "edge"):
                combined.add_node(f"inter_{node}", **ft_topo.graph.nodes[node])

        # Connect node representatives to edge switches
        for i, rep in enumerate(node_representatives):
            if i < len(ft_topo.hosts):
                host = ft_topo.hosts[i]
                # Find the edge switch this host connects to
                for neighbor in ft_topo.graph.neighbors(host):
                    if ft_topo.graph.nodes[neighbor]["layer"] == "edge":
                        combined.add_edge(
                            rep, f"inter_{neighbor}",
                            bw_gbps=config.inter_bw_gbps,
                            latency_us=config.inter_latency_us,
                            link_type="inter_node",
                        )

        # Add switch-to-switch edges
        for u, v, data in ft_topo.graph.edges(data=True):
            u_layer = ft_topo.graph.nodes[u].get("layer", "")
            v_layer = ft_topo.graph.nodes[v].get("layer", "")
            if u_layer != "host" and v_layer != "host":
                combined.add_edge(f"inter_{u}", f"inter_{v}", **data)

    elif config.inter_type == "torus":
        t_config = TorusConfig(
            dims=config.torus_dims,
            link_bw_gbps=config.inter_bw_gbps,
            link_latency_us=config.inter_latency_us,
        )
        t_topo = build_torus(t_config)

        # Map torus nodes to node representatives
        for i, rep in enumerate(node_representatives):
            if i < len(t_topo.nodes):
                torus_node = t_topo.nodes[i]
                for neighbor_name in t_topo.graph.neighbors(torus_node):
                    j = t_topo.nodes.index(neighbor_name)
                    if j < len(node_representatives):
                        other_rep = node_representatives[j]
                        if not combined.has_edge(rep, other_rep):
                            edge_data = t_topo.graph[torus_node][neighbor_name]
                            combined.add_edge(
                                rep, other_rep,
                                bw_gbps=edge_data["bw_gbps"],
                                latency_us=edge_data["latency_us"],
                                link_type="inter_node",
                            )

    return ClusterTopology(
        graph=combined,
        config=config,
        gpu_nodes=all_gpus,
        node_to_gpus=node_to_gpus,
        total_gpus=len(all_gpus),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a cluster topology")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--nodes", type=int, default=4, help="Number of nodes")
    parser.add_argument("--gpus-per-node", type=int, default=8)
    args = parser.parse_args()

    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = ClusterConfig(num_nodes=args.nodes, gpus_per_node=args.gpus_per_node)

    cluster = build_cluster(cfg)

    print(f"Cluster topology: {cfg.inter_type}")
    print(f"  Nodes:         {cfg.num_nodes}")
    print(f"  GPUs/node:     {cfg.gpus_per_node}")
    print(f"  Total GPUs:    {cluster.total_gpus}")
    print(f"  Graph nodes:   {cluster.graph.number_of_nodes()}")
    print(f"  Graph edges:   {cluster.graph.number_of_edges()}")
    print(f"  Intra-node:    {cfg.intra_type} ({cfg.intra_generation})")
    print(f"  Inter-node:    {cfg.inter_type} ({cfg.inter_bw_gbps} Gbps)")
