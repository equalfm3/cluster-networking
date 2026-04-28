"""Hop-based latency model with congestion modeling.

Computes end-to-end latency for messages traversing a network topology,
accounting for:
- Per-hop propagation and switching delay
- Serialization delay (message size / link bandwidth)
- Queuing delay from congestion (M/M/1 model)
- Software stack overhead (driver, protocol processing)

The congestion model uses an M/M/1 queuing approximation where the
queuing delay grows as link utilization approaches capacity.

Reference:
    Hoefler et al., "Characterizing the Influence of System Noise on
    Large-Scale Applications" (2010)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import networkx as nx
import numpy as np


@dataclass
class LatencyParams:
    """Parameters for the latency model.

    Attributes:
        switch_delay_us: Per-switch processing delay in microseconds.
        propagation_delay_us_per_m: Propagation delay per meter of cable.
        cable_length_m: Average cable length between switches in meters.
        software_overhead_us: One-time software stack overhead.
        congestion_utilization: Average link utilization (0 to 1) for
            congestion modeling. 0 means no congestion.
    """

    switch_delay_us: float = 0.3
    propagation_delay_us_per_m: float = 0.005  # ~5 ns/m for fiber
    cable_length_m: float = 5.0
    software_overhead_us: float = 2.0
    congestion_utilization: float = 0.0


def hop_latency(
    num_hops: int,
    message_bytes: int,
    link_bw_gbps: float = 100.0,
    params: Optional[LatencyParams] = None,
) -> dict[str, float]:
    """Compute end-to-end latency for a message traversing multiple hops.

    Total latency = software_overhead + num_hops * (switch_delay +
    propagation_delay + serialization_delay + queuing_delay)

    Args:
        num_hops: Number of network hops.
        message_bytes: Message size in bytes.
        link_bw_gbps: Link bandwidth in Gbps.
        params: Latency model parameters. Uses defaults if None.

    Returns:
        Dictionary with component latencies and total in microseconds.
    """
    if params is None:
        params = LatencyParams()

    # Serialization delay: time to push all bytes onto the link
    bw_bytes_per_us = link_bw_gbps * 1e9 / 8 / 1e6  # Gbps -> bytes/us
    serialization_us = message_bytes / bw_bytes_per_us if bw_bytes_per_us > 0 else 0

    # Propagation delay per hop
    prop_per_hop = params.propagation_delay_us_per_m * params.cable_length_m

    # Queuing delay using M/M/1 model: W = rho / (mu * (1 - rho))
    rho = params.congestion_utilization
    if 0 < rho < 1:
        service_rate = bw_bytes_per_us / message_bytes if message_bytes > 0 else 1.0
        queuing_us = rho / (service_rate * (1 - rho))
    else:
        queuing_us = 0.0

    per_hop = params.switch_delay_us + prop_per_hop + queuing_us
    total = params.software_overhead_us + num_hops * per_hop + serialization_us

    return {
        "software_overhead_us": params.software_overhead_us,
        "switch_delay_us": num_hops * params.switch_delay_us,
        "propagation_us": num_hops * prop_per_hop,
        "serialization_us": serialization_us,
        "queuing_us": num_hops * queuing_us,
        "total_us": total,
    }


def path_latency(
    graph: nx.Graph,
    path: list[str],
    message_bytes: int,
    params: Optional[LatencyParams] = None,
) -> dict[str, float]:
    """Compute latency along a specific path in a topology graph.

    Uses per-edge bandwidth and latency attributes from the graph.

    Args:
        graph: Network topology graph with edge attributes.
        path: Ordered list of node IDs forming the path.
        message_bytes: Message size in bytes.
        params: Latency model parameters. Uses defaults if None.

    Returns:
        Dictionary with component latencies and total in microseconds.
    """
    if params is None:
        params = LatencyParams()

    total_switch = 0.0
    total_serial = 0.0
    total_prop = 0.0
    total_queue = 0.0

    for i in range(len(path) - 1):
        edge = graph[path[i]][path[i + 1]]
        bw_gbps = edge.get("bw_gbps", edge.get("bw_gbs", 100.0) * 8)
        link_lat = edge.get("latency_us", params.switch_delay_us)

        bw_bytes_per_us = bw_gbps * 1e9 / 8 / 1e6
        serial = message_bytes / bw_bytes_per_us if bw_bytes_per_us > 0 else 0

        total_switch += link_lat
        total_serial = max(total_serial, serial)  # Pipelined: only count once
        total_prop += params.propagation_delay_us_per_m * params.cable_length_m

        rho = params.congestion_utilization
        if 0 < rho < 1 and message_bytes > 0:
            service_rate = bw_bytes_per_us / message_bytes
            total_queue += rho / (service_rate * (1 - rho))

    total = params.software_overhead_us + total_switch + total_serial + total_prop + total_queue

    return {
        "software_overhead_us": params.software_overhead_us,
        "switch_delay_us": total_switch,
        "propagation_us": total_prop,
        "serialization_us": total_serial,
        "queuing_us": total_queue,
        "total_us": total,
    }


def congestion_sweep(
    num_hops: int = 4,
    message_bytes: int = 1_000_000,
    link_bw_gbps: float = 100.0,
    utilization_range: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Sweep link utilization to show congestion impact on latency.

    Args:
        num_hops: Number of network hops.
        message_bytes: Message size in bytes.
        link_bw_gbps: Link bandwidth in Gbps.
        utilization_range: Array of utilization values (0 to <1).

    Returns:
        Dictionary with utilization and latency arrays.
    """
    if utilization_range is None:
        utilization_range = np.linspace(0.0, 0.95, 50)

    latencies = np.zeros(len(utilization_range))

    for i, rho in enumerate(utilization_range):
        params = LatencyParams(congestion_utilization=float(rho))
        result = hop_latency(num_hops, message_bytes, link_bw_gbps, params)
        latencies[i] = result["total_us"]

    return {
        "utilization": utilization_range,
        "latency_us": latencies,
    }


def latency_heatmap(
    hop_range: Optional[np.ndarray] = None,
    size_range: Optional[np.ndarray] = None,
    link_bw_gbps: float = 100.0,
    params: Optional[LatencyParams] = None,
) -> dict[str, np.ndarray]:
    """Generate a latency heatmap over hop count and message size.

    Args:
        hop_range: Array of hop counts.
        size_range: Array of message sizes in bytes.
        link_bw_gbps: Link bandwidth in Gbps.
        params: Latency model parameters.

    Returns:
        Dictionary with hops, sizes, and 2D latency matrix.
    """
    if hop_range is None:
        hop_range = np.arange(1, 11)
    if size_range is None:
        size_range = np.logspace(3, 9, 20).astype(int)  # 1KB to 1GB

    latency_matrix = np.zeros((len(hop_range), len(size_range)))

    for i, hops in enumerate(hop_range):
        for j, size in enumerate(size_range):
            result = hop_latency(int(hops), int(size), link_bw_gbps, params)
            latency_matrix[i, j] = result["total_us"]

    return {
        "hops": hop_range,
        "message_bytes": size_range,
        "latency_us": latency_matrix,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hop-based latency model")
    parser.add_argument("--hops", type=int, default=4, help="Number of hops")
    parser.add_argument("--message-bytes", type=int, default=1_000_000,
                        help="Message size in bytes")
    parser.add_argument("--bw", type=float, default=100.0,
                        help="Link bandwidth in Gbps")
    parser.add_argument("--congestion", type=float, default=0.0,
                        help="Link utilization (0-1)")
    args = parser.parse_args()

    params = LatencyParams(congestion_utilization=args.congestion)
    result = hop_latency(args.hops, args.message_bytes, args.bw, params)

    print(f"Latency Model: {args.hops} hops, {args.message_bytes} bytes")
    print(f"  Link BW: {args.bw} Gbps, Congestion: {args.congestion:.0%}")
    print("-" * 50)
    for component, value in result.items():
        print(f"  {component:25s}: {value:10.2f} us")
