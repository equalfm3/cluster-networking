"""Reduce-scatter collective operation simulators.

Implements two reduce-scatter algorithms:
1. Ring reduce-scatter: Each GPU reduces and forwards chunks around a ring.
   After p-1 steps, each GPU holds one fully reduced chunk.
2. Pairwise exchange: GPUs exchange data with partners at increasing
   distances, reducing data at each step.

Reduce-scatter is the first phase of ring all-reduce and is used in
ZeRO-style optimizer sharding where each GPU only needs a portion of
the reduced gradient.

Reference:
    Rabenseifner, "Optimization of Collective Reduction Operations" (2004)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.collectives.all_reduce import (
    CollectiveResult,
    CommParams,
    CommStep,
    _transfer_time,
)


def ring_reduce_scatter(params: Optional[CommParams] = None) -> CollectiveResult:
    """Simulate ring reduce-scatter.

    Data is divided into p chunks. In each of p-1 steps, every GPU sends
    one chunk to the next GPU in the ring, which reduces it with its local
    chunk. After all steps, GPU i holds the fully reduced chunk i.

    Total cost: (p-1) * (alpha + n/(p*beta))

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

    for phase_step in range(p - 1):
        step_time = _transfer_time(chunk_size, params)
        for rank in range(p):
            dst = (rank + 1) % p
            steps.append(CommStep(
                step_id=step_id, sender=rank, receiver=dst,
                bytes_transferred=chunk_size, time_us=step_time,
                operation="ring_reduce_scatter",
            ))
            total_bytes += chunk_size
        total_time += step_time
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="ring_reduce_scatter",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw * (p - 1) / p,
    )


def pairwise_exchange_reduce_scatter(
    params: Optional[CommParams] = None,
) -> CollectiveResult:
    """Simulate pairwise exchange reduce-scatter.

    At each step k (0 to log2(p)-1), GPU i exchanges data with GPU i XOR 2^k.
    Each exchange halves the data each GPU is responsible for. After log2(p)
    steps, each GPU holds its fully reduced portion.

    Total cost: log2(p) * alpha + (p-1)/p * n/beta

    This is optimal for small messages where latency dominates.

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

    current_size = n // 2  # Each step halves the data

    for level in range(num_levels):
        distance = 1 << (num_levels - 1 - level)
        step_time = _transfer_time(current_size, params)

        for rank in range(p):
            partner = rank ^ distance
            if partner < p:
                steps.append(CommStep(
                    step_id=step_id, sender=rank, receiver=partner,
                    bytes_transferred=current_size, time_us=step_time,
                    operation="pairwise_reduce",
                ))
                total_bytes += current_size

        total_time += step_time
        current_size = max(current_size // 2, n // p)
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="pairwise_exchange_reduce_scatter",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw * (p - 1) / p,
    )


def compare_reduce_scatter(params: CommParams) -> dict[str, CollectiveResult]:
    """Run both reduce-scatter algorithms and compare results.

    Args:
        params: Communication parameters.

    Returns:
        Dictionary mapping algorithm name to its result.
    """
    return {
        "ring": ring_reduce_scatter(params),
        "pairwise": pairwise_exchange_reduce_scatter(params),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulate reduce-scatter algorithms")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--message-size", type=str, default="1GB",
                        help="Message size (e.g., 1MB, 1GB)")
    parser.add_argument("--bandwidth", type=float, default=25.0,
                        help="Bandwidth in GB/s")
    parser.add_argument("--latency", type=float, default=5.0,
                        help="Latency in microseconds")
    args = parser.parse_args()

    size_str = args.message_size.upper()
    multipliers = {"KB": 1024, "MB": 1024**2, "GB": 1024**3}
    msg_bytes = int(float(size_str[:-2]) * multipliers.get(size_str[-2:], 1))

    comm = CommParams(
        alpha_us=args.latency, beta_gbs=args.bandwidth,
        num_gpus=args.num_gpus, message_bytes=msg_bytes,
    )

    print(f"Reduce-Scatter Comparison: {args.num_gpus} GPUs, {args.message_size}")
    print("-" * 60)

    results = compare_reduce_scatter(comm)
    for name, result in results.items():
        print(f"  {name:20s}: {result.total_time_us:10.1f} us "
              f"({result.bus_bandwidth_gbs:6.2f} GB/s bus BW)")
