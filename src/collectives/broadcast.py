"""Broadcast collective operation simulators.

Implements two broadcast algorithms:
1. Binomial tree broadcast: Root sends to partners at exponentially
   increasing distances. Optimal for small messages (latency-bound).
2. Pipeline broadcast: Message is split into chunks and pipelined
   through a linear chain. Optimal for large messages (bandwidth-bound).

Broadcast is used to distribute model weights, hyperparameters, and
random seeds from a root GPU to all other GPUs.

Reference:
    Bruck et al., "Efficient Algorithms for All-to-All Communications
    in Multiport Message-Passing Systems" (1997)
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


def binomial_tree_broadcast(
    params: Optional[CommParams] = None, root: int = 0
) -> CollectiveResult:
    """Simulate binomial tree broadcast.

    At step k, each GPU that already has the data sends it to a partner
    at distance 2^(log2(p)-1-k). The number of GPUs with data doubles
    at each step.

    Total cost: log2(p) * (alpha + n/beta)

    Args:
        params: Communication parameters. Uses defaults if None.
        root: Rank of the root GPU that initiates the broadcast.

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

    # Track which GPUs have the data
    has_data = {root}

    for level in range(num_levels):
        stride = 1 << (num_levels - 1 - level)
        step_time = _transfer_time(n, params)
        new_receivers: set[int] = set()

        for sender in sorted(has_data):
            receiver = sender + stride
            if receiver < p and receiver not in has_data:
                steps.append(CommStep(
                    step_id=step_id, sender=sender, receiver=receiver,
                    bytes_transferred=n, time_us=step_time,
                    operation="tree_broadcast",
                ))
                total_bytes += n
                new_receivers.add(receiver)

        has_data |= new_receivers
        total_time += step_time
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="binomial_tree_broadcast",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw,
    )


def pipeline_broadcast(
    params: Optional[CommParams] = None,
    root: int = 0,
    num_chunks: int = 0,
) -> CollectiveResult:
    """Simulate pipeline broadcast.

    The message is split into chunks and sent through a linear chain
    of GPUs. While GPU i sends chunk k to GPU i+1, GPU i-1 sends
    chunk k+1 to GPU i. This overlaps communication and achieves
    near-optimal bandwidth for large messages.

    Total cost: (p-1+C-1) * (alpha + n/(C*beta))
    where C is the number of chunks.

    Args:
        params: Communication parameters. Uses defaults if None.
        root: Rank of the root GPU.
        num_chunks: Number of pipeline chunks. If 0, auto-selects based
            on message size and GPU count.

    Returns:
        CollectiveResult with step-by-step simulation.
    """
    if params is None:
        params = CommParams()

    p = params.num_gpus
    n = params.message_bytes

    if num_chunks <= 0:
        # Heuristic: use enough chunks to keep the pipeline full
        num_chunks = max(p, 4)

    chunk_size = n // num_chunks
    if chunk_size == 0:
        chunk_size = n
        num_chunks = 1

    steps: list[CommStep] = []
    total_time = 0.0
    total_bytes = 0
    step_id = 0

    # Build a linear chain starting from root
    chain = list(range(root, p)) + list(range(0, root))

    # Pipeline: total steps = (p-1) + (num_chunks - 1)
    total_pipeline_steps = (p - 1) + (num_chunks - 1)

    for t in range(total_pipeline_steps):
        step_time = _transfer_time(chunk_size, params)
        step_has_transfer = False

        for hop in range(p - 1):
            chunk_id = t - hop
            if 0 <= chunk_id < num_chunks:
                sender = chain[hop]
                receiver = chain[hop + 1]
                steps.append(CommStep(
                    step_id=step_id, sender=sender, receiver=receiver,
                    bytes_transferred=chunk_size, time_us=step_time,
                    operation=f"pipeline_chunk_{chunk_id}",
                ))
                total_bytes += chunk_size
                step_has_transfer = True

        if step_has_transfer:
            total_time += step_time
        step_id += 1

    bus_bw = (n / (total_time * 1e-6)) / 1e9 if total_time > 0 else 0.0

    return CollectiveResult(
        algorithm="pipeline_broadcast",
        total_time_us=total_time,
        total_bytes=total_bytes,
        steps=steps,
        bus_bandwidth_gbs=bus_bw,
        algorithm_bandwidth_gbs=bus_bw,
    )


def compare_broadcast(params: CommParams) -> dict[str, CollectiveResult]:
    """Run both broadcast algorithms and compare results.

    Args:
        params: Communication parameters.

    Returns:
        Dictionary mapping algorithm name to its result.
    """
    return {
        "binomial_tree": binomial_tree_broadcast(params),
        "pipeline": pipeline_broadcast(params),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulate broadcast algorithms")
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

    print(f"Broadcast Comparison: {args.num_gpus} GPUs, {args.message_size}")
    print("-" * 60)

    results = compare_broadcast(comm)
    for name, result in results.items():
        print(f"  {name:20s}: {result.total_time_us:10.1f} us "
              f"({result.bus_bandwidth_gbs:6.2f} GB/s bus BW)")
