"""All-reduce collective operation simulators.

Implements ring all-reduce, tree all-reduce, and recursive halving-doubling
algorithms. Each simulates communication steps using the alpha-beta model:
T = alpha + n/beta (latency + message_size / bandwidth).

Reference: Thakur et al., "Optimization of Collective Communication
Operations in MPICH" (2005)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CommParams:
    """Communication parameters for the alpha-beta cost model."""
    alpha_us: float = 5.0
    beta_gbs: float = 25.0
    num_gpus: int = 8
    message_bytes: int = 1_000_000_000


@dataclass
class CommStep:
    """A single communication step in a collective operation."""
    step_id: int
    sender: int
    receiver: int
    bytes_transferred: int
    time_us: float
    operation: str = "send"


@dataclass
class CollectiveResult:
    """Result of simulating a collective operation."""
    algorithm: str
    total_time_us: float
    total_bytes: int
    steps: list[CommStep] = field(default_factory=list)
    bus_bandwidth_gbs: float = 0.0
    algorithm_bandwidth_gbs: float = 0.0


def _transfer_time(nbytes: int, params: CommParams) -> float:
    """Compute transfer time using the alpha-beta model."""
    bw_bytes_per_us = params.beta_gbs * 1e3
    return params.alpha_us + nbytes / bw_bytes_per_us


def ring_all_reduce(params: Optional[CommParams] = None) -> CollectiveResult:
    """Simulate ring all-reduce.

    Two phases: reduce-scatter (p-1 steps) then all-gather (p-1 steps).
    Each step transfers n/p bytes. Total cost: 2(p-1) * (alpha + n/(p*beta))

    Args:
        params: Communication parameters. Uses defaults if None.

    Returns:
        CollectiveResult with step-by-step simulation.
    """
    if params is None:
        params = CommParams()

    p = params.num_gpus
    n = params.message_bytes
    chunk_size = n // p
    steps: list[CommStep] = []
    total_time = 0.0
    total_bytes = 0
    step_id = 0

    # Phase 1: Reduce-scatter (p-1 steps)
    for phase_step in range(p - 1):
        step_time = _transfer_time(chunk_size, params)
        for rank in range(p):
            dst = (rank + 1) % p
            steps.append(CommStep(
                step_id=step_id, sender=rank, receiver=dst,
                bytes_transferred=chunk_size, time_us=step_time,
                operation="reduce_scatter",
            ))
            total_bytes += chunk_size
        total_time += step_time
        step_id += 1

    # Phase 2: All-gather (p-1 steps)
    for phase_step in range(p - 1):
        step_time = _transfer_time(chunk_size, params)
        for rank in range(p):
            dst = (rank + 1) % p
            steps.append(CommStep(
                step_id=step_id, sender=rank, receiver=dst,
                bytes_transferred=chunk_size, time_us=step_time,
                operation="all_gather",
            ))
            total_bytes += chunk_size
        total_time += step_time
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0
    algo_bw = bus_bw * (2.0 * (p - 1) / p) if p > 1 else bus_bw

    return CollectiveResult(
        algorithm="ring_all_reduce",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=algo_bw,
    )


def tree_all_reduce(params: Optional[CommParams] = None) -> CollectiveResult:
    """Simulate tree (reduce + broadcast) all-reduce.

    Binomial tree for both phases. Total cost: 2 * log2(p) * (alpha + n/beta)

    Args:
        params: Communication parameters. Uses defaults if None.

    Returns:
        CollectiveResult with step-by-step simulation.
    """
    if params is None:
        params = CommParams()

    p = params.num_gpus
    n = params.message_bytes
    num_levels = int(math.ceil(math.log2(p))) if p > 1 else 0
    steps: list[CommStep] = []
    total_time = 0.0
    total_bytes = 0
    step_id = 0

    # Phase 1: Reduce to root (binomial tree)
    for level in range(num_levels):
        stride = 1 << level
        step_time = _transfer_time(n, params)
        for rank in range(p):
            if rank % (2 * stride) == 0:
                partner = rank + stride
                if partner < p:
                    steps.append(CommStep(
                        step_id=step_id, sender=partner, receiver=rank,
                        bytes_transferred=n, time_us=step_time,
                        operation="tree_reduce",
                    ))
                    total_bytes += n
        total_time += step_time
        step_id += 1

    # Phase 2: Broadcast from root (reverse binomial tree)
    for level in range(num_levels - 1, -1, -1):
        stride = 1 << level
        step_time = _transfer_time(n, params)
        for rank in range(p):
            if rank % (2 * stride) == 0:
                partner = rank + stride
                if partner < p:
                    steps.append(CommStep(
                        step_id=step_id, sender=rank, receiver=partner,
                        bytes_transferred=n, time_us=step_time,
                        operation="tree_broadcast",
                    ))
                    total_bytes += n
        total_time += step_time
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="tree_all_reduce",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw,
    )


def recursive_halving_doubling(
    params: Optional[CommParams] = None,
) -> CollectiveResult:
    """Simulate recursive halving-doubling all-reduce.

    Uses distance-doubling exchanges: GPU i communicates with GPU i XOR 2^k.
    Total cost: log2(p) * alpha + 2*(p-1)/p * n/beta

    Args:
        params: Communication parameters. Uses defaults if None.

    Returns:
        CollectiveResult with step-by-step simulation.
    """
    if params is None:
        params = CommParams()

    p = params.num_gpus
    n = params.message_bytes
    num_levels = int(math.ceil(math.log2(p))) if p > 1 else 0
    steps: list[CommStep] = []
    total_time = 0.0
    total_bytes = 0
    step_id = 0

    # Phase 1: Recursive halving (reduce-scatter)
    current_size = n
    for level in range(num_levels):
        send_size = current_size // 2
        distance = 1 << (num_levels - 1 - level)
        step_time = _transfer_time(send_size, params)

        for rank in range(p):
            partner = rank ^ distance  # XOR to find partner
            if partner < p:
                steps.append(CommStep(
                    step_id=step_id, sender=rank, receiver=partner,
                    bytes_transferred=send_size, time_us=step_time,
                    operation="halving_reduce",
                ))
                total_bytes += send_size

        total_time += step_time
        current_size = send_size
        step_id += 1

    # Phase 2: Recursive doubling (all-gather)
    for level in range(num_levels):
        distance = 1 << level
        step_time = _transfer_time(current_size, params)

        for rank in range(p):
            partner = rank ^ distance
            if partner < p:
                steps.append(CommStep(
                    step_id=step_id, sender=rank, receiver=partner,
                    bytes_transferred=current_size, time_us=step_time,
                    operation="doubling_gather",
                ))
                total_bytes += current_size

        total_time += step_time
        current_size *= 2
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="recursive_halving_doubling",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw,
    )


def compare_algorithms(params: CommParams) -> dict[str, CollectiveResult]:
    """Run all three all-reduce algorithms and compare results.

    Args:
        params: Communication parameters.

    Returns:
        Dictionary mapping algorithm name to its result.
    """
    return {
        "ring": ring_all_reduce(params),
        "tree": tree_all_reduce(params),
        "recursive_hd": recursive_halving_doubling(params),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Simulate all-reduce algorithms")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--message-size", type=str, default="1GB")
    parser.add_argument("--bandwidth", type=float, default=25.0)
    parser.add_argument("--latency", type=float, default=5.0)
    args = parser.parse_args()
    size_str = args.message_size.upper()
    multipliers = {"KB": 1024, "MB": 1024**2, "GB": 1024**3}
    msg_bytes = int(float(size_str[:-2]) * multipliers.get(size_str[-2:], 1))
    comm = CommParams(args.latency, args.bandwidth, args.num_gpus, msg_bytes)
    print(f"All-Reduce: {args.num_gpus} GPUs, {args.message_size}")
    for name, r in compare_algorithms(comm).items():
        print(f"  {name:20s}: {r.total_time_us:10.1f} us ({r.bus_bandwidth_gbs:.2f} GB/s)")
