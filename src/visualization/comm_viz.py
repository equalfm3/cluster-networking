"""Visualization tools for communication patterns and topologies.

Generates matplotlib figures for topology graphs, communication heatmaps,
scaling curves, bandwidth plots, and latency breakdowns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def plot_topology(
    graph: nx.Graph, title: str = "Network Topology",
    color_attr: str = "layer", save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize a network topology graph with nodes colored by layer/type.

    Args:
        graph: NetworkX graph to visualize.
        title: Plot title.
        color_attr: Node attribute to use for coloring.
        save_path: If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Assign colors based on node attribute
    color_map = {
        "core": "#e74c3c",
        "aggregation": "#f39c12",
        "edge": "#3498db",
        "host": "#2ecc71",
        "gpu": "#9b59b6",
        "nvswitch": "#e67e22",
        "pcie_switch": "#95a5a6",
    }

    colors = []
    for node in graph.nodes():
        attr = graph.nodes[node].get(color_attr, graph.nodes[node].get("node_type", ""))
        colors.append(color_map.get(attr, "#bdc3c7"))

    # Choose layout
    if any(graph.nodes[n].get("layer") == "core" for n in graph.nodes()):
        # Hierarchical layout for fat-tree
        pos = _hierarchical_layout(graph)
    else:
        pos = nx.spring_layout(graph, seed=42, k=2.0)

    nx.draw_networkx(
        graph, pos, ax=ax,
        node_color=colors, node_size=300,
        font_size=6, font_weight="bold",
        edge_color="#cccccc", width=0.5,
        with_labels=True,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def _hierarchical_layout(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    """Compute hierarchical positions for a fat-tree graph.

    Args:
        graph: Fat-tree graph with 'layer' node attributes.

    Returns:
        Dictionary mapping node ID to (x, y) position.
    """
    layers = {"core": 3, "aggregation": 2, "edge": 1, "host": 0}
    pos: dict[str, tuple[float, float]] = {}

    for layer_name, y in layers.items():
        nodes = [n for n in graph.nodes() if graph.nodes[n].get("layer") == layer_name]
        for i, node in enumerate(sorted(nodes)):
            x = (i - len(nodes) / 2) * 1.5
            pos[node] = (x, y)

    return pos


def plot_comm_heatmap(
    comm_matrix: np.ndarray, title: str = "Communication Pattern",
    labels: Optional[list[str]] = None, save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a communication pattern heatmap showing data volume between GPU pairs.

    Args:
        comm_matrix: 2D array where [i][j] = bytes from GPU i to GPU j.
        title: Plot title.
        labels: Optional axis labels for each GPU.
        save_path: If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    im = ax.imshow(comm_matrix, cmap="YlOrRd", aspect="auto")
    fig.colorbar(im, ax=ax, label="Bytes transferred")

    if labels:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)

    ax.set_xlabel("Destination GPU")
    ax.set_ylabel("Source GPU")
    ax.set_title(title, fontsize=14, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_scaling_curves(
    gpu_counts: list[int], strong_efficiency: list[float],
    weak_efficiency: list[float], title: str = "Scaling Efficiency",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot strong and weak scaling efficiency curves.

    Args:
        gpu_counts: List of GPU counts.
        strong_efficiency: Strong scaling efficiency values (0-1).
        weak_efficiency: Weak scaling efficiency values (0-1).
        title: Plot title.
        save_path: If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Strong scaling
    ax1.plot(gpu_counts, strong_efficiency, "o-", color="#e74c3c",
             linewidth=2, markersize=8, label="Actual")
    ax1.axhline(y=1.0, color="#95a5a6", linestyle="--", label="Ideal")
    ax1.axhline(y=0.7, color="#f39c12", linestyle=":", label="70% threshold")
    ax1.set_xlabel("Number of GPUs")
    ax1.set_ylabel("Efficiency")
    ax1.set_title("Strong Scaling", fontsize=12, fontweight="bold")
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0, 1.1)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Weak scaling
    ax2.plot(gpu_counts, weak_efficiency, "s-", color="#3498db",
             linewidth=2, markersize=8, label="Actual")
    ax2.axhline(y=1.0, color="#95a5a6", linestyle="--", label="Ideal")
    ax2.axhline(y=0.7, color="#f39c12", linestyle=":", label="70% threshold")
    ax2.set_xlabel("Number of GPUs")
    ax2.set_ylabel("Efficiency")
    ax2.set_title("Weak Scaling", fontsize=12, fontweight="bold")
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 1.1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_bandwidth_curve(
    message_sizes: np.ndarray, ring_bw: np.ndarray, tree_bw: np.ndarray,
    peak_bw: float = 25.0, title: str = "Bandwidth vs Message Size",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot effective bandwidth as a function of message size.

    Args:
        message_sizes: Array of message sizes in bytes.
        ring_bw: Ring all-reduce bandwidth in GB/s.
        tree_bw: Tree all-reduce bandwidth in GB/s.
        peak_bw: Peak link bandwidth in GB/s.
        title: Plot title.
        save_path: If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    sizes_mb = message_sizes / (1024**2)

    ax.semilogx(sizes_mb, ring_bw, "o-", color="#e74c3c",
                linewidth=2, markersize=4, label="Ring all-reduce")
    ax.semilogx(sizes_mb, tree_bw, "s-", color="#3498db",
                linewidth=2, markersize=4, label="Tree all-reduce")
    ax.axhline(y=peak_bw, color="#95a5a6", linestyle="--",
               label=f"Peak BW ({peak_bw} GB/s)")

    ax.set_xlabel("Message Size (MB)")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_latency_breakdown(
    components: dict[str, float], title: str = "Latency Breakdown",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a stacked bar chart of latency components."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Filter out total and zero values
    filtered = {k: v for k, v in components.items()
                if k != "total_us" and v > 0}

    colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6"]
    names = list(filtered.keys())
    values = list(filtered.values())

    bottom = 0.0
    for i, (name, val) in enumerate(zip(names, values)):
        ax.bar("Latency", val, bottom=bottom,
               color=colors[i % len(colors)], label=name, edgecolor="white")
        bottom += val

    ax.set_ylabel("Latency (μs)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def generate_ring_comm_matrix(num_gpus: int, chunk_bytes: int) -> np.ndarray:
    """Generate a communication matrix for ring all-reduce.

    Args:
        num_gpus: Number of GPUs in the ring.
        chunk_bytes: Bytes per chunk transfer.

    Returns:
        2D numpy array of communication volumes.
    """
    matrix = np.zeros((num_gpus, num_gpus))
    for i in range(num_gpus):
        j = (i + 1) % num_gpus
        matrix[i, j] = chunk_bytes * 2 * (num_gpus - 1)  # Both phases
    return matrix


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Communication visualization")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    chunk = 1_000_000_000 // args.num_gpus
    matrix = generate_ring_comm_matrix(args.num_gpus, chunk)
    labels = [f"GPU {i}" for i in range(args.num_gpus)]
    sp = str(save_dir / "comm_heatmap.png") if save_dir else None
    plot_comm_heatmap(matrix, f"Ring All-Reduce ({args.num_gpus} GPUs)", labels, sp)
    gpus = [1, 2, 4, 8, 16, 32, 64]
    sp = str(save_dir / "scaling.png") if save_dir else None
    plot_scaling_curves(gpus, [1,.98,.95,.90,.82,.70,.55], [1,.99,.97,.95,.92,.88,.83], save_path=sp)
    print(f"Generated visualizations for {args.num_gpus} GPUs")
    if not save_dir:
        plt.show()
