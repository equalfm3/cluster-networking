# GPU Cluster Networking Simulator

Simulates collective communication operations, network topologies, and scaling behavior for GPU clusters used in distributed deep learning — covering the full stack from NVLink interconnects to data center fat-tree networks.

## Theory & Background

### Why Collective Communication Matters

Training a large language model across 64 GPUs means every GPU computes gradients on its local data, then all GPUs must agree on the combined result before taking the next optimization step. This "agreement" is a collective communication operation — and it happens thousands of times per training run. If the communication is slow, GPUs sit idle waiting for data instead of computing. At scale, the difference between a well-optimized and a naive communication strategy can mean weeks of wasted GPU time.

The core challenge: how do you move terabytes of gradient data between GPUs as fast as possible, given the physical constraints of network bandwidth and latency?

### Collective Operations

Four fundamental collective operations underpin distributed training:

- **All-reduce**: Every GPU starts with local gradients and ends with the sum of all gradients. This is the workhorse of data-parallel training — called once per backward pass.
- **All-gather**: Every GPU starts with a shard and ends with the complete tensor. Used in model parallelism to reconstruct full activations.
- **Reduce-scatter**: Every GPU starts with full data and ends with a reduced shard. The first phase of ring all-reduce, also used in ZeRO optimizer sharding.
- **Broadcast**: One GPU sends data to all others. Used for distributing model weights, hyperparameters, and random seeds.

```mermaid
flowchart LR
    subgraph All-Reduce
        direction TB
        AR1["GPU 0: [1,2]"] --> AR_R["Sum"]
        AR2["GPU 1: [3,4]"] --> AR_R
        AR3["GPU 2: [5,6]"] --> AR_R
        AR_R --> AR_O1["GPU 0: [9,12]"]
        AR_R --> AR_O2["GPU 1: [9,12]"]
        AR_R --> AR_O3["GPU 2: [9,12]"]
    end

    subgraph All-Gather
        direction TB
        AG1["GPU 0: [A]"] --> AG_R["Concat"]
        AG2["GPU 1: [B]"] --> AG_R
        AG3["GPU 2: [C]"] --> AG_R
        AG_R --> AG_O1["GPU 0: [A,B,C]"]
        AG_R --> AG_O2["GPU 1: [A,B,C]"]
        AG_R --> AG_O3["GPU 2: [A,B,C]"]
    end
```

### All-Reduce Algorithms

The choice of all-reduce algorithm depends on message size and GPU count:

**Ring all-reduce** splits data into $p$ chunks (where $p$ is the GPU count) and passes them around a logical ring in two phases. In the reduce-scatter phase, each GPU sends one chunk to its neighbor and reduces the incoming chunk with its local data. After $p-1$ steps, each GPU holds one fully reduced chunk. The all-gather phase then circulates these reduced chunks so every GPU has the complete result.

Ring is bandwidth-optimal for large messages because each GPU sends exactly $2(p-1)/p$ of the total data, approaching $2n$ bytes total regardless of GPU count.

**Tree all-reduce** uses a binomial tree to first reduce all data to a root GPU, then broadcast the result back. It takes $2 \log_2(p)$ steps, each transferring the full message. This is better for small messages where the $\log_2(p)$ latency terms beat the ring's $p-1$ terms.

**Recursive halving-doubling** combines the best of both: it uses distance-doubling exchanges where GPU $i$ communicates with GPU $i \oplus 2^k$ at step $k$. The halving phase reduces data while the doubling phase gathers it. This achieves $\log_2(p)$ latency terms with near-optimal bandwidth.

```mermaid
sequenceDiagram
    participant G0 as GPU 0
    participant G1 as GPU 1
    participant G2 as GPU 2
    participant G3 as GPU 3

    Note over G0,G3: Ring All-Reduce: Reduce-Scatter Phase
    G0->>G1: chunk 0
    G1->>G2: chunk 1
    G2->>G3: chunk 2
    G3->>G0: chunk 3

    G0->>G1: chunk 3 (reduced)
    G1->>G2: chunk 0 (reduced)
    G2->>G3: chunk 1 (reduced)
    G3->>G0: chunk 2 (reduced)

    Note over G0,G3: Ring All-Reduce: All-Gather Phase
    G0->>G1: reduced chunk 3
    G1->>G2: reduced chunk 0
    G2->>G3: reduced chunk 1
    G3->>G0: reduced chunk 2
```

### Mathematical Foundation

Communication cost is modeled using the **alpha-beta model**, where each point-to-point transfer costs:

```math
T_{\text{p2p}} = \alpha + \frac{n}{\beta}
```

where $\alpha$ is the per-message startup latency (microseconds), $n$ is the message size (bytes), and $\beta$ is the link bandwidth (bytes/second).

For **ring all-reduce** with $p$ GPUs and message size $n$:

```math
T_{\text{ring}} = 2(p-1) \left( \alpha + \frac{n}{p \cdot \beta} \right)
```

The ring sends $2(p-1)$ messages, each of size $n/p$. As $p$ grows, the per-step data shrinks, keeping total data volume near $2n$.

For **tree all-reduce**:

```math
T_{\text{tree}} = 2 \log_2(p) \left( \alpha + \frac{n}{\beta} \right)
```

The tree sends $2\log_2(p)$ messages of full size $n$. Fewer steps but more data per step.

The crossover point where ring becomes faster than tree occurs when:

```math
(p-1) \cdot \frac{n}{p \cdot \beta} < \log_2(p) \cdot \frac{n}{\beta}
```

which simplifies to $n > \frac{p \cdot \alpha \cdot \beta \cdot \log_2(p)}{p - 1 - \log_2(p)}$ — typically around 1-10 MB for modern clusters.

**Scaling efficiency** measures how well additional GPUs translate to speedup. Strong scaling efficiency with communication overhead is:

```math
\eta_{\text{strong}}(p) = \frac{1}{f + \frac{1-f}{p} + \frac{T_{\text{comm}}(p)}{T_{\text{compute}}(1)}}
```

where $f$ is the serial fraction (Amdahl's law) and $T_{\text{comm}}(p)$ is the all-reduce time for $p$ GPUs.

### Network Topologies

The physical network determines the bandwidth and latency between any pair of GPUs. Three topologies dominate GPU clusters:

**Fat-tree** (Clos network): The standard data center topology. A $k$-ary fat-tree has $k$ pods, each with $k/2$ edge and $k/2$ aggregation switches, plus $(k/2)^2$ core switches. It provides full bisection bandwidth — any permutation traffic pattern achieves line rate. Used in most InfiniBand and Ethernet GPU clusters.

**3D Torus**: Each node connects to 6 neighbors ($\pm x, \pm y, \pm z$) with wrap-around links at boundaries. Provides uniform bandwidth and predictable hop counts. Used in Google TPU pods and Fujitsu Fugaku. The diameter is $\lfloor d_x/2 \rfloor + \lfloor d_y/2 \rfloor + \lfloor d_z/2 \rfloor$ for a torus with dimensions $d_x \times d_y \times d_z$.

**NVLink/NVSwitch**: Intra-node GPU interconnect. DGX A100 nodes use 6 NVSwitches to provide all-to-all connectivity at 300 GB/s per GPU — 12x faster than InfiniBand. This creates a two-level hierarchy: fast intra-node communication and slower inter-node communication.

```mermaid
graph TD
    subgraph Fat-Tree
        C1[Core 0] --- A1[Agg 0]
        C1 --- A2[Agg 1]
        C2[Core 1] --- A1
        C2 --- A2
        A1 --- E1[Edge 0]
        A1 --- E2[Edge 1]
        A2 --- E3[Edge 2]
        A2 --- E4[Edge 3]
        E1 --- H1[GPU 0]
        E1 --- H2[GPU 1]
        E2 --- H3[GPU 2]
        E2 --- H4[GPU 3]
    end

    subgraph NVSwitch Node
        NV1[NVSwitch 0] --- G1[GPU 0]
        NV1 --- G2[GPU 1]
        NV1 --- G3[GPU 2]
        NV1 --- G4[GPU 3]
        NV2[NVSwitch 1] --- G1
        NV2 --- G2
        NV2 --- G3
        NV2 --- G4
    end
```

### Communication-Computation Overlap

In practice, communication doesn't have to block computation. PyTorch DDP groups gradients into buckets and starts the all-reduce for each bucket as soon as its layers finish the backward pass. While bucket $k$'s gradients are being communicated, the backward pass continues computing bucket $k+1$'s gradients.

The overlap efficiency depends on the ratio of computation to communication time and the number of buckets. With enough buckets and sufficient compute, nearly all communication can be hidden behind computation.

Pipeline parallelism takes this further: the model is split across stages, and micro-batches are pipelined so that while stage $i$ processes micro-batch $m$, stage $i-1$ processes micro-batch $m+1$. The pipeline bubble fraction is approximately $(p-1)/(p-1+m)$ where $p$ is the number of stages and $m$ is the number of micro-batches.

```mermaid
gantt
    title Pipeline Parallelism (4 stages, 6 micro-batches)
    dateFormat X
    axisFormat %s

    section Stage 0
        F0 :0, 1
        F1 :1, 2
        F2 :2, 3
        B0 :5, 7
        B1 :7, 9

    section Stage 1
        F0 :1, 2
        F1 :2, 3
        F2 :3, 4
        B0 :6, 8
        B1 :8, 10

    section Stage 2
        F0 :2, 3
        F1 :3, 4
        F2 :4, 5
        B0 :7, 9
        B1 :9, 11

    section Stage 3
        F0 :3, 4
        F1 :4, 5
        F2 :5, 6
        B0 :8, 10
        B1 :10, 12
```

### Tradeoffs and Design Decisions

| Algorithm | Latency Terms | Bandwidth Factor | Best For |
|-----------|:---:|:---:|---|
| Ring | $2(p-1)$ | $2(p-1)/p \cdot n$ | Large messages (>10 MB) |
| Tree | $2\log_2(p)$ | $2\log_2(p) \cdot n$ | Small messages (<1 MB) |
| Recursive HD | $\log_2(p)$ | $\approx 2(p-1)/p \cdot n$ | Medium messages, power-of-2 GPUs |

| Topology | Bisection BW | Diameter | Cost | Best For |
|----------|:---:|:---:|:---:|---|
| Fat-tree | Full | $2\log_2(k)$ | High (many switches) | General-purpose clusters |
| 3D Torus | $O(n^{2/3})$ | $3 \lfloor d/2 \rfloor$ | Low (no switches) | Regular patterns, TPU pods |
| NVSwitch | Full (intra-node) | 2 | Very high | Intra-node, DGX systems |

### Key References

- Thakur et al., "Optimization of Collective Communication Operations in MPICH" (2005) — [Paper](https://www.mcs.anl.gov/~thakur/papers/ijhpca-coll.pdf)
- Al-Fares et al., "A Scalable, Commodity Data Center Network Architecture" (SIGCOMM 2008) — [Paper](https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf)
- Rabenseifner, "Optimization of Collective Reduction Operations" (2004) — [Paper](https://link.springer.com/chapter/10.1007/978-3-540-24685-5_1)
- Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training" (VLDB 2020) — [arXiv](https://arxiv.org/abs/2006.15704)
- NVIDIA, "DGX A100 System Architecture" (2020) — [White Paper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/dgx-a100/dgxa100-system-architecture-white-paper.pdf)

## Real-World Applications

GPU cluster networking directly determines how fast organizations can train and deploy large AI models. The difference between a well-optimized and poorly-optimized communication strategy can cut training time from months to weeks.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Cloud AI providers | Optimizing multi-tenant GPU cluster utilization for training jobs | 20-40% higher throughput through topology-aware job placement |
| AI research labs | Training foundation models (GPT, LLaMA) across thousands of GPUs | Scaling efficiency above 80% at 1000+ GPUs saves millions in compute costs |
| Semiconductor companies | Designing next-generation GPU interconnects (NVLink, NVSwitch) | Bandwidth modeling guides hardware investment decisions worth billions |
| Enterprise ML teams | Distributed fine-tuning of large models on cloud GPU instances | Communication overlap analysis identifies bottlenecks before expensive runs |
| HPC centers | Running scientific simulations on GPU supercomputers | Topology-aware scheduling reduces job completion time by 15-30% |

## Project Structure

```
cluster-networking/
├── src/
│   ├── __init__.py
│   ├── collectives/
│   │   ├── __init__.py
│   │   ├── all_reduce.py          # Ring, tree, recursive halving-doubling
│   │   ├── all_gather.py          # Ring, recursive doubling
│   │   ├── reduce_scatter.py      # Ring, pairwise exchange
│   │   └── broadcast.py           # Binomial tree, pipeline
│   ├── topology/
│   │   ├── __init__.py
│   │   ├── fat_tree.py            # K-ary fat-tree generator
│   │   ├── torus.py               # 3D torus with wrap-around
│   │   ├── nvlink.py              # NVLink/NVSwitch modeling
│   │   └── builder.py             # Multi-level topology builder
│   ├── modeling/
│   │   ├── __init__.py
│   │   ├── bandwidth.py           # Alpha-beta bandwidth model
│   │   ├── latency.py             # Hop-based latency + congestion
│   │   └── overlap.py             # Comm-compute overlap analysis
│   ├── optimization/
│   │   ├── __init__.py
│   │   ├── placement.py           # Topology-aware job placement
│   │   └── scaling.py             # Strong/weak scaling prediction
│   └── visualization/
│       ├── __init__.py
│       └── comm_viz.py            # Topology, heatmap, scaling plots
├── configs/
│   ├── dgx_cluster.yaml           # DGX A100 cluster config
│   └── cloud_cluster.yaml         # Cloud GPU cluster config
├── notebooks/
│   └── walkthrough.ipynb          # End-to-end demonstration
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Simulate all-reduce algorithms on 8 GPUs with 1 GB message
python -m src.collectives.all_reduce --num-gpus 8 --message-size 1GB

# Build a fat-tree topology
python -m src.topology.fat_tree --k 4 --bw 100

# Analyze bandwidth vs message size
python -m src.modeling.bandwidth --num-gpus 8 --bandwidth 25

# Compare job placement strategies
python -m src.optimization.placement --num-gpus 16 --nodes 8

# Predict scaling efficiency for a 7B model
python -m src.optimization.scaling --model-size 7B --gpu-range 1,2,4,8,16,32,64

# Build a full cluster from config
python -m src.topology.builder --config configs/dgx_cluster.yaml
```

## Implementation Details

### What makes this non-trivial

- **Hierarchical topology modeling**: Real clusters have two bandwidth tiers — NVLink intra-node (300 GB/s) and InfiniBand inter-node (25 GB/s). The builder composes these into a single graph where placement decisions must respect the 12x bandwidth gap.
- **Algorithm selection crossover**: The simulator computes the exact message size where ring all-reduce becomes faster than tree all-reduce, which depends on the specific cluster's latency and bandwidth parameters.
- **Congestion modeling**: The M/M/1 queuing model captures how latency explodes as link utilization approaches capacity — a critical effect that simple bandwidth models miss entirely.
- **Overlap simulation**: Bucketed gradient communication is simulated step-by-step, tracking which buckets overlap with which layers' backward passes, rather than using a simple max(compute, comm) approximation.
