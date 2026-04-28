"""NVLink/NVSwitch intra-node topology modeling.

Models the high-bandwidth GPU interconnect topologies found inside DGX-style
nodes. NVLink provides direct GPU-to-GPU connections, while NVSwitch enables
all-to-all connectivity within a node. This module supports:

- DGX A100: 8 GPUs connected via 6 NVSwitches (all-to-all, 600 GB/s per GPU)
- DGX H100: 8 GPUs connected via 4 NVSwitches (900 GB/s per GPU)
- PCIe-only: GPUs connected through PCIe switches (lower bandwidth fallback)

Reference:
    NVIDIA DGX A100 System Architecture White Paper (2020)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import networkx as nx


class NVLinkGeneration(Enum):
    """NVLink generation with per-link bandwidth."""

    NVLINK3 = "nvlink3"  # A100: 50 GB/s per link (bidirectional)
    NVLINK4 = "nvlink4"  # H100: 50 GB/s per sub-link, 900 GB/s total per GPU
    PCIE4 = "pcie4"      # PCIe Gen4: 32 GB/s per x16 slot
    PCIE5 = "pcie5"      # PCIe Gen5: 64 GB/s per x16 slot


# Bandwidth per link in GB/s (bidirectional)
LINK_BW_GBS: dict[NVLinkGeneration, float] = {
    NVLinkGeneration.NVLINK3: 50.0,
    NVLinkGeneration.NVLINK4: 50.0,
    NVLinkGeneration.PCIE4: 32.0,
    NVLinkGeneration.PCIE5: 64.0,
}

# Latency per link in microseconds
LINK_LATENCY_US: dict[NVLinkGeneration, float] = {
    NVLinkGeneration.NVLINK3: 0.7,
    NVLinkGeneration.NVLINK4: 0.5,
    NVLinkGeneration.PCIE4: 1.5,
    NVLinkGeneration.PCIE5: 1.2,
}


@dataclass
class NVLinkConfig:
    """Configuration for an intra-node GPU topology.

    Attributes:
        num_gpus: Number of GPUs in the node (typically 4 or 8).
        generation: NVLink/PCIe generation.
        num_switches: Number of NVSwitches (0 for direct NVLink or PCIe).
        links_per_pair: Number of NVLink connections between each GPU pair
            (used when num_switches == 0 for direct topologies).
    """

    num_gpus: int = 8
    generation: NVLinkGeneration = NVLinkGeneration.NVLINK3
    num_switches: int = 6
    links_per_pair: int = 2


@dataclass
class NVLinkTopology:
    """An intra-node GPU interconnect topology.

    Attributes:
        graph: The networkx graph with GPUs and optional NVSwitch nodes.
        config: The configuration used to build this topology.
        gpus: List of GPU node IDs.
        switches: List of NVSwitch node IDs (empty for direct topologies).
        gpu_bandwidth_gbs: Total bandwidth available per GPU in GB/s.
    """

    graph: nx.Graph
    config: NVLinkConfig
    gpus: list[str] = field(default_factory=list)
    switches: list[str] = field(default_factory=list)
    gpu_bandwidth_gbs: float = 0.0


def build_nvswitch_topology(config: Optional[NVLinkConfig] = None) -> NVLinkTopology:
    """Build an NVSwitch-based all-to-all topology.

    Each GPU connects to every NVSwitch, and each NVSwitch provides a
    crossbar between all GPUs. This gives full bisection bandwidth.

    Args:
        config: NVLink configuration. Uses DGX A100 defaults if None.

    Returns:
        An NVLinkTopology with the complete graph.
    """
    if config is None:
        config = NVLinkConfig()

    graph = nx.Graph()
    gpus: list[str] = []
    switches: list[str] = []

    link_bw = LINK_BW_GBS[config.generation]
    link_lat = LINK_LATENCY_US[config.generation]

    # Create GPU nodes
    for i in range(config.num_gpus):
        name = f"gpu_{i}"
        graph.add_node(name, node_type="gpu", gpu_id=i)
        gpus.append(name)

    # Create NVSwitch nodes and connect to all GPUs
    for s in range(config.num_switches):
        sw_name = f"nvswitch_{s}"
        graph.add_node(sw_name, node_type="nvswitch", switch_id=s)
        switches.append(sw_name)

        for gpu_name in gpus:
            graph.add_edge(
                gpu_name, sw_name,
                bw_gbs=link_bw,
                latency_us=link_lat,
                link_type=config.generation.value,
            )

    # Total bandwidth per GPU = num_switches * link_bw
    gpu_bw = config.num_switches * link_bw

    return NVLinkTopology(
        graph=graph, config=config, gpus=gpus,
        switches=switches, gpu_bandwidth_gbs=gpu_bw,
    )


def build_direct_nvlink_topology(
    config: Optional[NVLinkConfig] = None,
) -> NVLinkTopology:
    """Build a direct GPU-to-GPU NVLink topology (no NVSwitch).

    Creates a ring or mesh of direct NVLink connections between GPUs.
    Used for smaller nodes or older architectures without NVSwitch.

    Args:
        config: NVLink configuration. Uses 4-GPU ring defaults if None.

    Returns:
        An NVLinkTopology with direct GPU-to-GPU links.
    """
    if config is None:
        config = NVLinkConfig(num_gpus=4, num_switches=0, links_per_pair=2)

    graph = nx.Graph()
    gpus: list[str] = []

    link_bw = LINK_BW_GBS[config.generation]
    link_lat = LINK_LATENCY_US[config.generation]

    for i in range(config.num_gpus):
        name = f"gpu_{i}"
        graph.add_node(name, node_type="gpu", gpu_id=i)
        gpus.append(name)

    # Connect in a ring plus cross-links for higher connectivity
    for i in range(config.num_gpus):
        # Ring neighbor
        j = (i + 1) % config.num_gpus
        pair_bw = link_bw * config.links_per_pair
        graph.add_edge(
            gpus[i], gpus[j],
            bw_gbs=pair_bw,
            latency_us=link_lat,
            link_type=config.generation.value,
        )

        # Cross-link for 4+ GPUs (connect to node across the ring)
        if config.num_gpus >= 4:
            cross = (i + config.num_gpus // 2) % config.num_gpus
            if cross != j and not graph.has_edge(gpus[i], gpus[cross]):
                graph.add_edge(
                    gpus[i], gpus[cross],
                    bw_gbs=link_bw,
                    latency_us=link_lat,
                    link_type=config.generation.value,
                )

    # Per-GPU bandwidth = sum of all links from that GPU
    total_bw = sum(
        graph[gpus[0]][nbr]["bw_gbs"] for nbr in graph.neighbors(gpus[0])
    )

    return NVLinkTopology(
        graph=graph, config=config, gpus=gpus,
        switches=[], gpu_bandwidth_gbs=total_bw,
    )


def build_pcie_topology(config: Optional[NVLinkConfig] = None) -> NVLinkTopology:
    """Build a PCIe-based GPU topology.

    GPUs connect through a shared PCIe switch. All GPU-to-GPU traffic
    traverses the switch, resulting in lower bandwidth than NVLink.

    Args:
        config: Configuration with PCIe generation. Uses PCIe4 defaults if None.

    Returns:
        An NVLinkTopology with PCIe switch connectivity.
    """
    if config is None:
        config = NVLinkConfig(
            num_gpus=4, generation=NVLinkGeneration.PCIE4,
            num_switches=1, links_per_pair=1,
        )

    graph = nx.Graph()
    gpus: list[str] = []

    link_bw = LINK_BW_GBS[config.generation]
    link_lat = LINK_LATENCY_US[config.generation]

    sw_name = "pcie_switch_0"
    graph.add_node(sw_name, node_type="pcie_switch")

    for i in range(config.num_gpus):
        name = f"gpu_{i}"
        graph.add_node(name, node_type="gpu", gpu_id=i)
        gpus.append(name)
        graph.add_edge(
            name, sw_name,
            bw_gbs=link_bw,
            latency_us=link_lat,
            link_type=config.generation.value,
        )

    return NVLinkTopology(
        graph=graph, config=config, gpus=gpus,
        switches=[sw_name], gpu_bandwidth_gbs=link_bw,
    )


def get_gpu_pair_bandwidth(topology: NVLinkTopology, gpu_a: str, gpu_b: str) -> float:
    """Get the effective bandwidth between two GPUs in GB/s.

    For NVSwitch topologies, bandwidth is the sum across all switch paths.
    For direct topologies, it is the direct link bandwidth.

    Args:
        topology: The intra-node topology.
        gpu_a: First GPU node ID.
        gpu_b: Second GPU node ID.

    Returns:
        Effective bandwidth in GB/s.
    """
    if topology.graph.has_edge(gpu_a, gpu_b):
        return topology.graph[gpu_a][gpu_b]["bw_gbs"]

    # For NVSwitch: bandwidth = num_switches * per-switch link BW
    # (each switch provides an independent path)
    link_bw = LINK_BW_GBS[topology.config.generation]
    common_switches = set(topology.graph.neighbors(gpu_a)) & set(
        topology.graph.neighbors(gpu_b)
    )
    return len(common_switches) * link_bw


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build NVLink/NVSwitch topology")
    parser.add_argument("--type", choices=["nvswitch", "direct", "pcie"],
                        default="nvswitch", help="Topology type")
    parser.add_argument("--gpus", type=int, default=8, help="Number of GPUs")
    args = parser.parse_args()

    if args.type == "nvswitch":
        cfg = NVLinkConfig(num_gpus=args.gpus)
        topo = build_nvswitch_topology(cfg)
    elif args.type == "direct":
        cfg = NVLinkConfig(num_gpus=args.gpus, num_switches=0)
        topo = build_direct_nvlink_topology(cfg)
    else:
        cfg = NVLinkConfig(num_gpus=args.gpus, generation=NVLinkGeneration.PCIE4,
                           num_switches=1)
        topo = build_pcie_topology(cfg)

    print(f"Intra-node topology: {args.type}")
    print(f"  GPUs:          {len(topo.gpus)}")
    print(f"  Switches:      {len(topo.switches)}")
    print(f"  Per-GPU BW:    {topo.gpu_bandwidth_gbs:.0f} GB/s")
    print(f"  Total edges:   {topo.graph.number_of_edges()}")

    if len(topo.gpus) >= 2:
        bw = get_gpu_pair_bandwidth(topo, topo.gpus[0], topo.gpus[1])
        print(f"  GPU0 <-> GPU1: {bw:.0f} GB/s")
