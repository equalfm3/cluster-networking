"""Alpha-beta bandwidth model for cluster networks.

Implements the LogP/LogGP-inspired alpha-beta model for predicting
communication costs in GPU clusters. The model captures:

- alpha: Per-message startup latency (software overhead, NIC processing)
- beta: Inverse bandwidth (time per byte of payload)
- gamma: Per-byte processing cost at the receiver (for reductions)

The effective bandwidth for collective operations depends on the algorithm,
message size, and number of participants.

Reference:
    Alexandrov et al., "LogGP: Incorporating Long Messages into the LogP
    Model" (1995)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AlphaBetaParams:
    """Parameters for the alpha-beta bandwidth model.

    Attributes:
        alpha_us: Startup latency per message in microseconds.
        bandwidth_gbs: Peak unidirectional bandwidth in GB/s.
        gamma_ns_per_byte: Per-byte reduction cost in nanoseconds.
        overhead_factor: Multiplicative overhead for protocol/header costs.
    """

    alpha_us: float = 5.0
    bandwidth_gbs: float = 25.0
    gamma_ns_per_byte: float = 0.1
    overhead_factor: float = 1.05


def point_to_point_time(
    message_bytes: int,
    params: Optional[AlphaBetaParams] = None,
) -> float:
    """Compute point-to-point transfer time using the alpha-beta model.

    T = alpha + message_bytes / bandwidth

    Args:
        message_bytes: Size of the message in bytes.
        params: Model parameters. Uses defaults if None.

    Returns:
        Transfer time in microseconds.
    """
    if params is None:
        params = AlphaBetaParams()

    # Convert GB/s to bytes/us: 1 GB/s = 1e9 bytes/s = 1e3 bytes/us
    bw_bytes_per_us = params.bandwidth_gbs * 1e3
    transfer_us = message_bytes / bw_bytes_per_us
    return (params.alpha_us + transfer_us) * params.overhead_factor


def effective_bandwidth(
    message_bytes: int,
    params: Optional[AlphaBetaParams] = None,
) -> float:
    """Compute effective bandwidth for a given message size.

    Effective BW = message_bytes / transfer_time. For small messages,
    latency dominates and effective BW is low. For large messages,
    effective BW approaches peak bandwidth.

    Args:
        message_bytes: Size of the message in bytes.
        params: Model parameters. Uses defaults if None.

    Returns:
        Effective bandwidth in GB/s.
    """
    if params is None:
        params = AlphaBetaParams()

    time_us = point_to_point_time(message_bytes, params)
    if time_us <= 0:
        return 0.0
    # bytes / us -> GB/s: divide by 1e3
    return (message_bytes / time_us) / 1e3


def ring_allreduce_time(
    message_bytes: int,
    num_gpus: int,
    params: Optional[AlphaBetaParams] = None,
) -> float:
    """Compute ring all-reduce time using the alpha-beta model.

    T_ring = 2(p-1) * [alpha + n/(p * beta)]

    The ring algorithm sends 2(p-1) messages, each of size n/p.

    Args:
        message_bytes: Total message size in bytes.
        num_gpus: Number of participating GPUs.
        params: Model parameters. Uses defaults if None.

    Returns:
        Total all-reduce time in microseconds.
    """
    if params is None:
        params = AlphaBetaParams()

    p = num_gpus
    chunk_bytes = message_bytes / p
    per_step = point_to_point_time(int(chunk_bytes), params)
    return 2 * (p - 1) * per_step


def tree_allreduce_time(
    message_bytes: int,
    num_gpus: int,
    params: Optional[AlphaBetaParams] = None,
) -> float:
    """Compute tree all-reduce time using the alpha-beta model.

    T_tree = 2 * log2(p) * [alpha + n/beta]

    The tree algorithm sends 2*log2(p) messages, each of full size n.

    Args:
        message_bytes: Total message size in bytes.
        num_gpus: Number of participating GPUs.
        params: Model parameters. Uses defaults if None.

    Returns:
        Total all-reduce time in microseconds.
    """
    if params is None:
        params = AlphaBetaParams()

    levels = math.ceil(math.log2(num_gpus)) if num_gpus > 1 else 0
    per_step = point_to_point_time(message_bytes, params)
    return 2 * levels * per_step


def collective_bandwidth_efficiency(
    message_bytes: int,
    num_gpus: int,
    algorithm: str = "ring",
    params: Optional[AlphaBetaParams] = None,
) -> dict[str, float]:
    """Compute bandwidth efficiency metrics for a collective operation.

    Returns the bus bandwidth (raw throughput) and algorithm bandwidth
    (accounting for the algorithm's overhead factor).

    Args:
        message_bytes: Total message size in bytes.
        num_gpus: Number of participating GPUs.
        algorithm: Algorithm name ("ring" or "tree").
        params: Model parameters. Uses defaults if None.

    Returns:
        Dictionary with bus_bw_gbs, algo_bw_gbs, and efficiency.
    """
    if params is None:
        params = AlphaBetaParams()

    if algorithm == "ring":
        time_us = ring_allreduce_time(message_bytes, num_gpus, params)
        # Ring overhead factor: 2(p-1)/p
        overhead = 2.0 * (num_gpus - 1) / num_gpus
    else:
        time_us = tree_allreduce_time(message_bytes, num_gpus, params)
        overhead = 2.0 * math.ceil(math.log2(num_gpus))

    if time_us <= 0:
        return {"bus_bw_gbs": 0.0, "algo_bw_gbs": 0.0, "efficiency": 0.0}

    bus_bw = (message_bytes / (time_us * 1e-6)) / 1e9
    algo_bw = bus_bw / overhead if overhead > 0 else 0.0
    efficiency = algo_bw / params.bandwidth_gbs

    return {
        "bus_bw_gbs": bus_bw,
        "algo_bw_gbs": algo_bw,
        "efficiency": efficiency,
    }


def bandwidth_vs_message_size(
    num_gpus: int,
    params: Optional[AlphaBetaParams] = None,
    min_bytes: int = 1024,
    max_bytes: int = 4 * 1024**3,
    num_points: int = 50,
) -> dict[str, np.ndarray]:
    """Compute effective bandwidth across a range of message sizes.

    Useful for generating bandwidth curves that show the transition
    from latency-bound to bandwidth-bound regimes.

    Args:
        num_gpus: Number of participating GPUs.
        params: Model parameters. Uses defaults if None.
        min_bytes: Minimum message size.
        max_bytes: Maximum message size.
        num_points: Number of data points.

    Returns:
        Dictionary with arrays: message_bytes, ring_bw_gbs, tree_bw_gbs.
    """
    if params is None:
        params = AlphaBetaParams()

    sizes = np.logspace(
        np.log10(min_bytes), np.log10(max_bytes), num_points
    ).astype(int)

    ring_bw = np.zeros(num_points)
    tree_bw = np.zeros(num_points)

    for i, size in enumerate(sizes):
        ring_time = ring_allreduce_time(int(size), num_gpus, params)
        tree_time = tree_allreduce_time(int(size), num_gpus, params)
        ring_bw[i] = (size / (ring_time * 1e-6)) / 1e9 if ring_time > 0 else 0
        tree_bw[i] = (size / (tree_time * 1e-6)) / 1e9 if tree_time > 0 else 0

    return {
        "message_bytes": sizes,
        "ring_bw_gbs": ring_bw,
        "tree_bw_gbs": tree_bw,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Alpha-beta bandwidth model")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--bandwidth", type=float, default=25.0,
                        help="Peak bandwidth in GB/s")
    parser.add_argument("--latency", type=float, default=5.0,
                        help="Latency in microseconds")
    args = parser.parse_args()

    params = AlphaBetaParams(alpha_us=args.latency, bandwidth_gbs=args.bandwidth)

    print(f"Alpha-Beta Model: {args.num_gpus} GPUs")
    print(f"  Peak BW: {args.bandwidth} GB/s, Latency: {args.latency} us")
    print("-" * 60)

    for size_label, size_bytes in [("1 KB", 1024), ("1 MB", 1024**2),
                                    ("100 MB", 100 * 1024**2), ("1 GB", 1024**3)]:
        eff_bw = effective_bandwidth(size_bytes, params)
        ring_t = ring_allreduce_time(size_bytes, args.num_gpus, params)
        tree_t = tree_allreduce_time(size_bytes, args.num_gpus, params)
        print(f"  {size_label:>8s}: P2P={eff_bw:.2f} GB/s, "
              f"Ring={ring_t:.0f} us, Tree={tree_t:.0f} us")
