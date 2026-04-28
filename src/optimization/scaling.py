"""Scaling efficiency prediction for distributed GPU training.

Models strong scaling (fixed problem size, more GPUs) and weak scaling
(fixed per-GPU work, more GPUs) efficiency. Incorporates:

1. Amdahl's law: Bounds speedup based on serial fraction.
2. Gustafson's law: Models weak scaling where problem size grows with GPUs.
3. Communication overhead: All-reduce cost that grows with GPU count.
4. Memory scaling: How model/batch size constraints change with GPU count.

Reference:
    Mattson et al., "MLPerf Training Benchmark" (2020)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ScalingConfig:
    """Configuration for scaling analysis."""
    serial_fraction: float = 0.02
    base_compute_us: float = 100_000.0
    param_bytes: int = 2_000_000_000
    comm_bandwidth_gbs: float = 25.0
    comm_latency_us: float = 5.0
    batch_size_per_gpu: int = 32
    memory_per_gpu_gb: float = 80.0
    model_memory_gb: float = 14.0


@dataclass
class ScalingResult:
    """Result of scaling analysis for a specific GPU count."""
    num_gpus: int
    speedup: float
    efficiency: float
    compute_time_us: float
    comm_time_us: float
    total_time_us: float
    throughput_samples_per_sec: float


def amdahl_speedup(num_gpus: int, serial_fraction: float) -> float:
    """Compute theoretical speedup using Amdahl's law.

    S(p) = 1 / (f + (1-f)/p)

    where f is the serial fraction and p is the number of processors.

    Args:
        num_gpus: Number of GPUs.
        serial_fraction: Fraction of serial work (0 to 1).

    Returns:
        Theoretical speedup.
    """
    if serial_fraction >= 1.0:
        return 1.0
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / num_gpus)


def gustafson_speedup(num_gpus: int, serial_fraction: float) -> float:
    """Compute theoretical speedup using Gustafson's law (weak scaling).

    S(p) = p - f * (p - 1)

    where f is the serial fraction and p is the number of processors.

    Args:
        num_gpus: Number of GPUs.
        serial_fraction: Fraction of serial work (0 to 1).

    Returns:
        Theoretical speedup for weak scaling.
    """
    return num_gpus - serial_fraction * (num_gpus - 1)


def allreduce_overhead(
    num_gpus: int,
    param_bytes: int,
    bandwidth_gbs: float,
    latency_us: float,
) -> float:
    """Compute ring all-reduce communication overhead.

    T_comm = 2(p-1) * [alpha + param_bytes/(p * beta)]

    Args:
        num_gpus: Number of GPUs.
        param_bytes: Parameter size in bytes.
        bandwidth_gbs: Bandwidth in GB/s.
        latency_us: Per-message latency in microseconds.

    Returns:
        Communication time in microseconds.
    """
    if num_gpus <= 1:
        return 0.0

    p = num_gpus
    chunk = param_bytes / p
    bw_bytes_per_us = bandwidth_gbs * 1e3
    per_step = latency_us + chunk / bw_bytes_per_us
    return 2 * (p - 1) * per_step


def strong_scaling(
    gpu_counts: Optional[list[int]] = None,
    config: Optional[ScalingConfig] = None,
) -> list[ScalingResult]:
    """Analyze strong scaling (fixed total work, more GPUs).

    As GPUs increase, per-GPU computation decreases but communication
    overhead grows. Efficiency drops as communication dominates.

    Args:
        gpu_counts: List of GPU counts to analyze.
        config: Scaling configuration. Uses defaults if None.

    Returns:
        List of ScalingResult for each GPU count.
    """
    if config is None:
        config = ScalingConfig()
    if gpu_counts is None:
        gpu_counts = [1, 2, 4, 8, 16, 32, 64]

    base_time = config.base_compute_us
    results: list[ScalingResult] = []

    for p in gpu_counts:
        # Parallel portion scales with GPUs
        parallel_compute = (1.0 - config.serial_fraction) * base_time / p
        serial_compute = config.serial_fraction * base_time
        compute_time = parallel_compute + serial_compute

        # Communication overhead
        comm_time = allreduce_overhead(
            p, config.param_bytes,
            config.comm_bandwidth_gbs, config.comm_latency_us,
        )

        total_time = compute_time + comm_time
        speedup = base_time / total_time if total_time > 0 else 1.0
        efficiency = speedup / p

        # Throughput: batch_size_per_gpu * p / total_time
        throughput = (config.batch_size_per_gpu * p) / (total_time * 1e-6)

        results.append(ScalingResult(
            num_gpus=p, speedup=speedup, efficiency=efficiency,
            compute_time_us=compute_time, comm_time_us=comm_time,
            total_time_us=total_time, throughput_samples_per_sec=throughput,
        ))

    return results


def weak_scaling(
    gpu_counts: Optional[list[int]] = None,
    config: Optional[ScalingConfig] = None,
) -> list[ScalingResult]:
    """Analyze weak scaling (fixed per-GPU work, more GPUs).

    Each GPU processes the same batch size. Total work grows linearly
    with GPU count. Ideal weak scaling maintains constant iteration time.

    Args:
        gpu_counts: List of GPU counts to analyze.
        config: Scaling configuration. Uses defaults if None.

    Returns:
        List of ScalingResult for each GPU count.
    """
    if config is None:
        config = ScalingConfig()
    if gpu_counts is None:
        gpu_counts = [1, 2, 4, 8, 16, 32, 64]

    base_time = config.base_compute_us
    results: list[ScalingResult] = []

    for p in gpu_counts:
        # Compute time stays constant (each GPU does same work)
        compute_time = base_time

        # Communication overhead grows with GPU count
        comm_time = allreduce_overhead(
            p, config.param_bytes,
            config.comm_bandwidth_gbs, config.comm_latency_us,
        )

        total_time = compute_time + comm_time
        # Weak scaling speedup: how much more total work we do
        speedup = p * base_time / total_time if total_time > 0 else float(p)
        efficiency = speedup / p

        throughput = (config.batch_size_per_gpu * p) / (total_time * 1e-6)

        results.append(ScalingResult(
            num_gpus=p, speedup=speedup, efficiency=efficiency,
            compute_time_us=compute_time, comm_time_us=comm_time,
            total_time_us=total_time, throughput_samples_per_sec=throughput,
        ))

    return results


def find_optimal_gpu_count(
    config: Optional[ScalingConfig] = None,
    max_gpus: int = 128,
    min_efficiency: float = 0.7,
) -> int:
    """Find the optimal GPU count that maintains minimum efficiency.

    Searches for the largest GPU count where scaling efficiency stays
    above the threshold. Beyond this point, adding GPUs wastes resources.

    Args:
        config: Scaling configuration. Uses defaults if None.
        max_gpus: Maximum GPU count to consider.
        min_efficiency: Minimum acceptable efficiency (0 to 1).

    Returns:
        Optimal number of GPUs.
    """
    if config is None:
        config = ScalingConfig()

    gpu_counts = [2**i for i in range(int(math.log2(max_gpus)) + 1)]
    results = strong_scaling(gpu_counts, config)

    optimal = 1
    for result in results:
        if result.efficiency >= min_efficiency:
            optimal = result.num_gpus
        else:
            break

    return optimal


def scaling_summary(
    config: Optional[ScalingConfig] = None,
) -> dict[str, list[ScalingResult]]:
    """Generate both strong and weak scaling analysis.

    Args:
        config: Scaling configuration. Uses defaults if None.

    Returns:
        Dictionary with "strong" and "weak" scaling results.
    """
    return {
        "strong": strong_scaling(config=config),
        "weak": weak_scaling(config=config),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Scaling efficiency prediction")
    parser.add_argument("--model-size", type=str, default="7B")
    parser.add_argument("--gpu-range", type=str, default="1,2,4,8,16,32,64")
    parser.add_argument("--bandwidth", type=float, default=25.0)
    args = parser.parse_args()
    size_str = args.model_size.upper()
    num_params = float(size_str[:-1]) * (1e9 if size_str.endswith("B") else 1e6)
    gpu_counts = [int(x) for x in args.gpu_range.split(",")]
    config = ScalingConfig(param_bytes=int(num_params * 4), comm_bandwidth_gbs=args.bandwidth)
    print(f"Scaling: {args.model_size} model, BW={args.bandwidth} GB/s")
    print(f"{'GPUs':>6s} {'Speedup':>8s} {'Efficiency':>10s} {'Comm us':>10s}")
    for r in strong_scaling(gpu_counts, config):
        print(f"{r.num_gpus:6d} {r.speedup:8.2f} {r.efficiency:10.1%} {r.comm_time_us:10.0f}")
    print(f"Optimal (>70% eff): {find_optimal_gpu_count(config)} GPUs")
