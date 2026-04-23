# AI Cluster Networking Simulator

Simulator for GPU cluster networking: NCCL collective operations (all-reduce, all-gather, reduce-scatter), network topology optimization (fat-tree, torus), bandwidth modeling, and communication-computation overlap analysis.

## What This Covers

- NCCL collective operation simulation: ring, tree, recursive halving-doubling
- Network topologies: fat-tree, 3D torus, DGX-style NVLink/NVSwitch
- Bandwidth and latency modeling for InfiniBand / RoCE
- Communication-computation overlap analysis
- Topology-aware job placement optimization
- Scaling efficiency prediction for N-GPU training
- Visualization of communication patterns

## Structure

```
├── src/
│   ├── collectives/
│   │   ├── all_reduce.py      # All-reduce algorithms
│   │   ├── all_gather.py      # All-gather algorithms
│   │   ├── reduce_scatter.py  # Reduce-scatter algorithms
│   │   └── broadcast.py       # Broadcast algorithms
│   ├── topology/
│   │   ├── fat_tree.py        # Fat-tree topology
│   │   ├── torus.py           # 3D torus topology
│   │   ├── nvlink.py          # NVLink/NVSwitch modeling
│   │   └── builder.py         # Topology builder
│   ├── modeling/
│   │   ├── bandwidth.py       # Bandwidth modeling
│   │   ├── latency.py         # Latency modeling
│   │   └── overlap.py         # Comm-compute overlap
│   ├── optimization/
│   │   ├── placement.py       # Job placement optimization
│   │   └── scaling.py         # Scaling efficiency prediction
│   └── visualization/
│       └── comm_viz.py        # Communication pattern viz
├── configs/
│   ├── dgx_cluster.yaml       # DGX-style cluster config
│   └── cloud_cluster.yaml     # Cloud GPU cluster config
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Simulate all-reduce on a 64-GPU fat-tree cluster
python -m src.collectives.all_reduce --topology fat_tree --num_gpus 64 --message_size 1GB
# Optimize job placement
python -m src.optimization.placement --config configs/dgx_cluster.yaml --num_gpus 32
# Predict scaling efficiency
python -m src.optimization.scaling --model_size 7B --gpu_range 1,2,4,8,16,32,64
```
