"""Communication-computation overlap analysis.

Models the overlap between gradient computation and gradient communication
in distributed training. Key concepts:

1. Bucketed all-reduce: Gradients are grouped into buckets and communicated
   as soon as a bucket is ready (PyTorch DDP approach).
2. Pipeline parallelism: Forward and backward passes are interleaved across
   micro-batches to keep all pipeline stages busy.
3. Overlap efficiency: The fraction of communication time that is hidden
   behind computation.

Reference:
    Li et al., "PyTorch Distributed: Experiences on Accelerating Data
    Parallel Training" (VLDB 2020)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class OverlapConfig:
    """Configuration for overlap analysis."""
    num_layers: int = 24
    layer_compute_us: float = 500.0
    layer_param_bytes: int = 50_000_000
    comm_bandwidth_gbs: float = 25.0
    comm_latency_us: float = 5.0
    num_buckets: int = 4
    num_gpus: int = 8


@dataclass
class OverlapResult:
    """Result of overlap analysis."""
    compute_time_us: float = 0.0
    comm_time_us: float = 0.0
    overlapped_time_us: float = 0.0
    exposed_comm_us: float = 0.0
    overlap_efficiency: float = 0.0
    speedup: float = 1.0


def bucket_comm_time(
    bucket_bytes: int,
    num_gpus: int,
    bandwidth_gbs: float,
    latency_us: float,
) -> float:
    """Compute ring all-reduce time for a single bucket.

    Uses the formula: T = 2(p-1) * [alpha + bucket_bytes/(p * beta)]

    Args:
        bucket_bytes: Size of the gradient bucket in bytes.
        num_gpus: Number of GPUs.
        bandwidth_gbs: Bandwidth in GB/s.
        latency_us: Per-message latency in microseconds.

    Returns:
        Communication time in microseconds.
    """
    p = num_gpus
    chunk = bucket_bytes / p
    bw_bytes_per_us = bandwidth_gbs * 1e3  # GB/s -> bytes/us
    per_step = latency_us + chunk / bw_bytes_per_us
    return 2 * (p - 1) * per_step


def analyze_bucketed_overlap(
    config: Optional[OverlapConfig] = None,
) -> OverlapResult:
    """Analyze communication-computation overlap with bucketed all-reduce.

    Simulates the backward pass where layers are computed in reverse order.
    Gradients are accumulated into buckets, and each bucket's all-reduce
    starts as soon as the bucket is full. Communication overlaps with
    computation of subsequent layers.

    Args:
        config: Overlap configuration. Uses defaults if None.

    Returns:
        OverlapResult with timing breakdown.
    """
    if config is None:
        config = OverlapConfig()

    total_compute = config.num_layers * config.layer_compute_us
    layers_per_bucket = max(1, config.num_layers // config.num_buckets)
    bucket_bytes = layers_per_bucket * config.layer_param_bytes

    total_comm = config.num_buckets * bucket_comm_time(
        bucket_bytes, config.num_gpus,
        config.comm_bandwidth_gbs, config.comm_latency_us,
    )

    # Simulate overlap: each bucket's comm starts after its layers finish
    # and overlaps with computation of remaining layers
    wall_clock = 0.0
    comm_remaining = 0.0

    for bucket_idx in range(config.num_buckets):
        # Compute time for this bucket's layers
        bucket_compute = layers_per_bucket * config.layer_compute_us

        # While computing, previous comm progresses
        comm_remaining = max(0, comm_remaining - bucket_compute)

        # Start this bucket's communication
        this_comm = bucket_comm_time(
            bucket_bytes, config.num_gpus,
            config.comm_bandwidth_gbs, config.comm_latency_us,
        )
        comm_remaining += this_comm
        wall_clock += bucket_compute

    # After all computation, wait for remaining communication
    wall_clock += comm_remaining
    exposed_comm = comm_remaining

    overlap_eff = 1.0 - (exposed_comm / total_comm) if total_comm > 0 else 1.0
    no_overlap_time = total_compute + total_comm
    speedup = no_overlap_time / wall_clock if wall_clock > 0 else 1.0

    return OverlapResult(
        compute_time_us=total_compute,
        comm_time_us=total_comm,
        overlapped_time_us=wall_clock,
        exposed_comm_us=exposed_comm,
        overlap_efficiency=max(0.0, overlap_eff),
        speedup=speedup,
    )


@dataclass
class PipelineConfig:
    """Configuration for pipeline parallelism analysis."""
    num_stages: int = 4
    num_micro_batches: int = 8
    forward_time_us: float = 1000.0
    backward_time_us: float = 2000.0
    comm_time_us: float = 100.0


@dataclass
class PipelineResult:
    """Result of pipeline parallelism analysis."""
    total_time_us: float = 0.0
    bubble_time_us: float = 0.0
    bubble_fraction: float = 0.0
    ideal_time_us: float = 0.0
    efficiency: float = 0.0
    stage_timeline: list[list[tuple[float, float, str]]] = field(
        default_factory=list
    )


def analyze_pipeline_parallelism(
    config: Optional[PipelineConfig] = None,
) -> PipelineResult:
    """Analyze pipeline parallelism with the 1F1B schedule.

    Models the GPipe/PipeDream 1F1B schedule where forward and backward
    passes are interleaved to minimize pipeline bubble time.

    Bubble fraction ≈ (p-1) / (p-1+m) where p = stages, m = micro-batches.

    Args:
        config: Pipeline configuration. Uses defaults if None.

    Returns:
        PipelineResult with timing and efficiency analysis.
    """
    if config is None:
        config = PipelineConfig()

    p = config.num_stages
    m = config.num_micro_batches
    f = config.forward_time_us + config.comm_time_us
    b = config.backward_time_us + config.comm_time_us

    # 1F1B schedule total time
    # Warmup: (p-1) forward passes
    # Steady state: m forward+backward pairs (but overlapped)
    # Cooldown: (p-1) backward passes
    warmup = (p - 1) * f
    steady = m * max(f, b)  # Bottleneck is the slower of fwd/bwd
    cooldown = (p - 1) * b
    total = warmup + steady + cooldown

    # Ideal time: all stages fully utilized
    ideal = m * (f + b)

    bubble = total - ideal
    bubble_frac = bubble / total if total > 0 else 0.0
    efficiency = ideal / total if total > 0 else 1.0

    # Build simplified timeline
    timeline: list[list[tuple[float, float, str]]] = []
    for stage in range(p):
        stage_events: list[tuple[float, float, str]] = []
        # Forward passes
        for mb in range(m):
            start = stage * f + mb * max(f, b)
            stage_events.append((start, start + config.forward_time_us, "forward"))
        # Backward passes
        for mb in range(m):
            start = warmup + mb * max(f, b) + stage * b
            stage_events.append((start, start + config.backward_time_us, "backward"))
        timeline.append(stage_events)

    return PipelineResult(
        total_time_us=total,
        bubble_time_us=bubble,
        bubble_fraction=bubble_frac,
        ideal_time_us=ideal,
        efficiency=efficiency,
        stage_timeline=timeline,
    )


def overlap_sensitivity(
    base_config: Optional[OverlapConfig] = None,
    bucket_range: Optional[list[int]] = None,
) -> dict[str, list[float]]:
    """Analyze how the number of buckets affects overlap efficiency.

    Args:
        base_config: Base configuration. Uses defaults if None.
        bucket_range: List of bucket counts to test.

    Returns:
        Dictionary with bucket counts and corresponding efficiencies.
    """
    if base_config is None:
        base_config = OverlapConfig()
    if bucket_range is None:
        bucket_range = [1, 2, 4, 8, 16, 32]

    efficiencies: list[float] = []
    speedups: list[float] = []

    for num_buckets in bucket_range:
        cfg = OverlapConfig(
            num_layers=base_config.num_layers,
            layer_compute_us=base_config.layer_compute_us,
            layer_param_bytes=base_config.layer_param_bytes,
            comm_bandwidth_gbs=base_config.comm_bandwidth_gbs,
            comm_latency_us=base_config.comm_latency_us,
            num_buckets=num_buckets,
            num_gpus=base_config.num_gpus,
        )
        result = analyze_bucketed_overlap(cfg)
        efficiencies.append(result.overlap_efficiency)
        speedups.append(result.speedup)

    return {
        "num_buckets": bucket_range,
        "overlap_efficiency": efficiencies,
        "speedup": speedups,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Comm-compute overlap analysis")
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--buckets", type=int, default=4)
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--bandwidth", type=float, default=25.0)
    args = parser.parse_args()
    cfg = OverlapConfig(num_layers=args.layers, num_buckets=args.buckets,
                        num_gpus=args.num_gpus, comm_bandwidth_gbs=args.bandwidth)
    result = analyze_bucketed_overlap(cfg)
    print(f"Overlap: {args.layers} layers, {args.buckets} buckets, {args.num_gpus} GPUs")
    print(f"  Compute: {result.compute_time_us:.0f} us, Comm: {result.comm_time_us:.0f} us")
    print(f"  Overlapped: {result.overlapped_time_us:.0f} us, Efficiency: {result.overlap_efficiency:.1%}")
    pipe = analyze_pipeline_parallelism()
    print(f"Pipeline (4 stages, 8 micro-batches): efficiency={pipe.efficiency:.1%}")
