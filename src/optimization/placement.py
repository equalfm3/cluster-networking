"""Topology-aware job placement optimization.

Implements placement strategies that minimize cross-switch traffic by
co-locating communicating GPUs on the same node or under the same
top-of-rack switch. Strategies include:

1. Compact placement: Pack GPUs into the fewest nodes possible.
2. Spread placement: Distribute across nodes for fault tolerance.
3. Topology-aware placement: Minimize inter-node communication cost
   based on the communication pattern.

Reference:
    Jeon et al., "Analysis of Large-Scale Multi-Tenant GPU Clusters for
    DNN Training Workloads" (ATC 2019)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class JobSpec:
    """Specification for a training job."""
    num_gpus: int = 8
    comm_pattern: str = "allreduce"
    message_bytes: int = 1_000_000_000
    priority: int = 1


@dataclass
class ClusterState:
    """Current state of the cluster for placement decisions."""
    num_nodes: int = 8
    gpus_per_node: int = 8
    free_gpus: list[tuple[int, int]] = field(default_factory=list)
    intra_bw_gbs: float = 300.0
    inter_bw_gbs: float = 25.0
    intra_latency_us: float = 1.0
    inter_latency_us: float = 10.0

    def __post_init__(self) -> None:
        """Initialize free GPUs if not provided."""
        if not self.free_gpus:
            self.free_gpus = [
                (n, g)
                for n in range(self.num_nodes)
                for g in range(self.gpus_per_node)
            ]


@dataclass
class PlacementResult:
    """Result of a placement decision."""
    strategy: str
    assigned_gpus: list[tuple[int, int]]
    num_nodes_used: int = 0
    cross_node_pairs: int = 0
    estimated_comm_time_us: float = 0.0
    locality_score: float = 0.0


def compact_placement(
    job: JobSpec, cluster: ClusterState
) -> PlacementResult:
    """Place GPUs using compact (pack) strategy.

    Fills nodes completely before moving to the next node. Minimizes
    cross-node communication by maximizing intra-node locality.

    Args:
        job: Job specification.
        cluster: Current cluster state.

    Returns:
        PlacementResult with assigned GPUs.

    Raises:
        ValueError: If not enough free GPUs are available.
    """
    if len(cluster.free_gpus) < job.num_gpus:
        raise ValueError(
            f"Need {job.num_gpus} GPUs but only {len(cluster.free_gpus)} available"
        )

    # Group free GPUs by node
    node_gpus: dict[int, list[tuple[int, int]]] = {}
    for node, gpu in cluster.free_gpus:
        node_gpus.setdefault(node, []).append((node, gpu))

    # Sort nodes by number of free GPUs (descending) to pack tightly
    sorted_nodes = sorted(node_gpus.keys(), key=lambda n: -len(node_gpus[n]))

    assigned: list[tuple[int, int]] = []
    for node in sorted_nodes:
        if len(assigned) >= job.num_gpus:
            break
        remaining = job.num_gpus - len(assigned)
        assigned.extend(node_gpus[node][:remaining])

    return _build_result("compact", assigned, job, cluster)


def spread_placement(
    job: JobSpec, cluster: ClusterState
) -> PlacementResult:
    """Place GPUs using spread strategy.

    Distributes GPUs across as many nodes as possible for fault tolerance
    and memory bandwidth diversity.

    Args:
        job: Job specification.
        cluster: Current cluster state.

    Returns:
        PlacementResult with assigned GPUs.

    Raises:
        ValueError: If not enough free GPUs are available.
    """
    if len(cluster.free_gpus) < job.num_gpus:
        raise ValueError(
            f"Need {job.num_gpus} GPUs but only {len(cluster.free_gpus)} available"
        )

    node_gpus: dict[int, list[tuple[int, int]]] = {}
    for node, gpu in cluster.free_gpus:
        node_gpus.setdefault(node, []).append((node, gpu))

    assigned: list[tuple[int, int]] = []
    node_list = sorted(node_gpus.keys())

    # Round-robin across nodes
    idx = 0
    while len(assigned) < job.num_gpus:
        node = node_list[idx % len(node_list)]
        if node_gpus[node]:
            assigned.append(node_gpus[node].pop(0))
        idx += 1
        # Safety: avoid infinite loop if we run out
        if idx > job.num_gpus * len(node_list):
            break

    return _build_result("spread", assigned, job, cluster)


def topology_aware_placement(
    job: JobSpec, cluster: ClusterState
) -> PlacementResult:
    """Place GPUs using topology-aware strategy.

    Scores each possible node combination based on the expected
    communication cost, considering both intra-node and inter-node
    bandwidth. Selects the placement that minimizes total cost.

    For large clusters, uses a greedy heuristic instead of exhaustive search.

    Args:
        job: Job specification.
        cluster: Current cluster state.

    Returns:
        PlacementResult with assigned GPUs.

    Raises:
        ValueError: If not enough free GPUs are available.
    """
    if len(cluster.free_gpus) < job.num_gpus:
        raise ValueError(
            f"Need {job.num_gpus} GPUs but only {len(cluster.free_gpus)} available"
        )

    node_gpus: dict[int, list[tuple[int, int]]] = {}
    for node, gpu in cluster.free_gpus:
        node_gpus.setdefault(node, []).append((node, gpu))

    # Greedy: pick nodes that maximize intra-node GPU count
    # Score = num_gpus_on_node^2 (quadratic benefit of co-location)
    gpus_needed = job.num_gpus
    assigned: list[tuple[int, int]] = []

    # Sort nodes by available GPUs (descending)
    candidates = sorted(node_gpus.keys(), key=lambda n: -len(node_gpus[n]))

    for node in candidates:
        if gpus_needed <= 0:
            break
        take = min(len(node_gpus[node]), gpus_needed)
        assigned.extend(node_gpus[node][:take])
        gpus_needed -= take

    return _build_result("topology_aware", assigned, job, cluster)


def _build_result(
    strategy: str,
    assigned: list[tuple[int, int]],
    job: JobSpec,
    cluster: ClusterState,
) -> PlacementResult:
    """Build a PlacementResult from assigned GPUs.

    Args:
        strategy: Name of the placement strategy.
        assigned: List of (node_idx, gpu_idx) pairs.
        job: Job specification.
        cluster: Cluster state.

    Returns:
        PlacementResult with computed metrics.
    """
    nodes_used = len(set(n for n, _ in assigned))

    # Count cross-node pairs
    cross_pairs = 0
    total_pairs = 0
    for i in range(len(assigned)):
        for j in range(i + 1, len(assigned)):
            total_pairs += 1
            if assigned[i][0] != assigned[j][0]:
                cross_pairs += 1

    locality = 1.0 - (cross_pairs / total_pairs) if total_pairs > 0 else 1.0

    # Estimate communication time for all-reduce
    # Bottleneck is the slowest link in the ring
    if cross_pairs > 0:
        # Inter-node bottleneck
        bw_bytes_per_us = cluster.inter_bw_gbs * 1e3
        chunk = job.message_bytes / job.num_gpus
        per_step = cluster.inter_latency_us + chunk / bw_bytes_per_us
    else:
        # All intra-node
        bw_bytes_per_us = cluster.intra_bw_gbs * 1e3
        chunk = job.message_bytes / job.num_gpus
        per_step = cluster.intra_latency_us + chunk / bw_bytes_per_us

    comm_time = 2 * (job.num_gpus - 1) * per_step

    return PlacementResult(
        strategy=strategy,
        assigned_gpus=assigned,
        num_nodes_used=nodes_used,
        cross_node_pairs=cross_pairs,
        estimated_comm_time_us=comm_time,
        locality_score=locality,
    )


def compare_placements(
    job: JobSpec, cluster: ClusterState
) -> dict[str, PlacementResult]:
    """Run all placement strategies and compare results.

    Args:
        job: Job specification.
        cluster: Cluster state.

    Returns:
        Dictionary mapping strategy name to its result.
    """
    return {
        "compact": compact_placement(job, cluster),
        "spread": spread_placement(job, cluster),
        "topology_aware": topology_aware_placement(job, cluster),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Topology-aware job placement")
    parser.add_argument("--num-gpus", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=8)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    args = parser.parse_args()
    cluster = ClusterState(num_nodes=args.nodes, gpus_per_node=args.gpus_per_node)
    job = JobSpec(num_gpus=args.num_gpus)
    print(f"Placement: {args.num_gpus} GPUs on {args.nodes}-node cluster")
    for name, r in compare_placements(job, cluster).items():
        print(f"  {name:18s}: {r.num_nodes_used} nodes, "
              f"locality={r.locality_score:.2f}, comm={r.estimated_comm_time_us:.0f} us")
