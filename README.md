# LRJO-PSO: Local-Repair and Joint-Position-Optimization Particle Swarm Algorithm for 3-D Multi-UAV Emergency Deployment

Official open-source implementation of **LRJO-PSO** and its lightweight variant **JO-PSO** for the paper:

> **A Local-Repair and Joint-Position-Optimization Particle Swarm Algorithm for 3-D Multi-UAV Emergency Communication Deployment**

## Overview

In post-disaster emergency communication networks, 3-D multi-UAV deployment must simultaneously satisfy:
1. **3-D hovering safety and obstacle avoidance** (both impenetrable full-height no-fly zones and fly-over finite-height obstacles, plus inter-UAV safety separation and collision-free takeoff-to-station paths);
2. **Hop-limited multi-UAV aerial backhaul connectivity** (all active service and relay-only UAVs rooted at a ground gateway within $H$ hops);
3. **Capacity-constrained probabilistic LoS user access** (each UAV serves at most $Q$ eligible ground users).

Following a user-count-prioritized two-level Pareto--lexicographic formulation, this repository provides:
- **Conditional Exact Evaluator** (`uav_research/evaluator.py`): decouples obstacle-avoiding path planning (Dijkstra on a 26-neighbor 3-D navigation graph), shortest-hop backhaul tree construction (BFS), and exact user association (Dinic maximum flow + fixed-flow minimum-cost flow) for any physically feasible layout.
- **Factor-Grouped MOPSO with Slot Matching** (`uav_research/l1.py`, `uav_research/l1_math.py`, `uav_research/l1_initialization.py`): integer-factor dynamic subswarm grouping, modified Jonker--Volgenant minimum-cost slot matching, and 3-stage root-connected constructive initialization.
- **Grouped Convex Local Repair** (`uav_research/l2_v3_episode.py`, `uav_research/l2_solver.py`): second-order cone programming (SOCP) repair via Clarabel with maximum-flow upper-bound pre-screening.
- **Joint Service--Relay Position Optimization** (`uav_research/l1_v3_joint.py`, `uav_research/l2_v3.py`): connectivity-preserving coordinated reconfiguration of zero-load UAVs and neighboring helper relays.
- **Eight External Baselines & Benchmark Maps** (`baselines/`, `data/benchmark_maps/`): Constrained NSGA-II, Coello-MOPSO, GDE3, HWWO-HSA, SAO-MPSO, Liu-MPSO, AFMPSO, and IW-PSO, together with the 12 held-out F-group 3-D disaster benchmark maps (`S1-F01`--`S6-F02`) and the 3-D scene generator.

## Repository Structure

```text
LRJO-PSO/
├── run_experiment.py          # Unified CLI for LRJO-PSO, JO-PSO, ablations, and baselines
├── configs/
│   └── v0.json                # Shared physical, search, and local-optimization parameters
├── uav_research/              # Core 3-D deployment model, exact evaluator, and LRJO-PSO
│   ├── model.py               # 3-D scenario, obstacles, channel parameters, canonical requests
│   ├── geometry.py            # 3-D collision avoidance and obstacle clearance
│   ├── navigation.py          # Directed 26-neighbor navigation graph and Dijkstra solver
│   ├── network.py             # BFS backhaul tree, Dinic max-flow, and min-cost flow
│   ├── evaluator.py           # Conditional exact evaluator (Proposition 1)
│   ├── l1.py                  # Factor-grouped MOPSO loop and lexicographic archives
│   ├── l1_initialization.py   # 3-stage root-connected constructive initialization
│   ├── l1_math.py             # Modified Jonker-Volgenant slot matching and velocity updates
│   ├── l1_v3_joint.py         # Joint service-relay position optimization (Algorithm 3)
│   ├── l2_v3_episode.py       # Local repair of infeasible candidates (Algorithm 2)
│   └── l2_solver.py           # Grouped SOCP repair solver via Clarabel
├── baselines/                 # Eight external algorithms, common feasible pool, scene generator
│   ├── multiobjective.py      # Constrained NSGA-II, Coello-MOPSO, GDE3, HWWO-HSA
│   ├── pso_variants.py        # SAO-MPSO, Liu-MPSO, AFMPSO, IW-PSO
│   ├── common_pool.py         # Shared 60-FE full-fleet feasible starting pool
│   └── scene_generator.py     # Procedural 3-D disaster benchmark scene generator
├── cuda/                      # Optional CUDA C++ kernel for initialization eligibility speedup
│   ├── eligibility.cu         # Numerically equivalent GPU kernel
│   └── check_eligibility.py   # CPU-vs-GPU exactness verification script
├── data/
│   └── benchmark_maps/        # 12 held-out F-group 3-D disaster benchmark maps (S1-F01..S6-F02)
├── tests/                     # Unit and end-to-end verification tests
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Installation

The codebase runs purely on CPU on Linux, Windows, and macOS.

```bash
pip install -r requirements.txt
```

> **Reference Environment for Paper Reproduction:** All experiments reported in the paper were executed on Linux x86-64 with `Python 3.12.16`, `NumPy 2.5.2`, `SciPy 1.18.0`, and `Clarabel 0.11.1` pinned to single-threaded execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).

## Quickstart

### 1. Fast End-to-End Smoke Demo (a few seconds on CPU)

```bash
python run_experiment.py --synthetic-demo --method jo-pso --budget 40 --population 8 --seed 1
```

### 2. Run JO-PSO or LRJO-PSO on a Held-Out 18 km Benchmark Map

```bash
# Lightweight JO-PSO (recommended for time-critical emergency deployment, ~19-20 min single-core)
python run_experiment.py --method jo-pso --map data/benchmark_maps/S1-F01.json --start native --seed 1 --budget 500

# Full LRJO-PSO (enables grouped SOCP local repair + joint position optimization)
python run_experiment.py --method lrjo-pso --map data/benchmark_maps/S1-F01.json --start native --seed 1 --budget 500
```

### 3. Run Ablation Variants and External Baselines

Available `--method` choices:
- **Proposed & ablation variants:** `lrjo-pso`, `jo-pso`, `lr-pso`, `base-pso`
- **External baselines:** `nsga2`, `coello-mopso`, `gde3`, `hwwo-hsa`, `sao-mpso`, `liu-mpso`, `afmpso`, `iw-pso`

```bash
# Common feasible start (60-FE shared feasible pool, 500-FE total budget)
python run_experiment.py --method jo-pso   --map data/benchmark_maps/S3-F01.json --start common --seed 1 --budget 500
python run_experiment.py --method sao-mpso --map data/benchmark_maps/S3-F01.json --start common --seed 1 --budget 500

# Equal 120-minute wall-clock comparison with uncapped external baseline
python run_experiment.py --method hwwo-hsa --map data/benchmark_maps/S3-F01.json --start common --seed 1 --budget 20000 --wall-seconds 7200
```

Each run writes `summary.json` (final served users $K$, flight cost $E_{\min}$, mean hops $\bar h_{\min}$, non-dominated peak-tier front, wall/CPU runtime) and `trace.jsonl` (per-evaluation progression) into `--out-dir`.

### 4. Run Unit & Integration Tests

```bash
python -m unittest discover -s tests -v
```

## Optional CUDA Acceleration (Initialization Only)

Search and formal evaluation run entirely on CPU. For large-scale batch runs on Linux machines with an NVIDIA GPU, `cuda/eligibility.cu` provides numerically equivalent acceleration for access-eligibility precomputation during initialization:

```bash
nvcc -O3 -shared -Xcompiler -fPIC cuda/eligibility.cu -o libuav_eligibility.so
python cuda/check_eligibility.py ./libuav_eligibility.so data/benchmark_maps/S1-F01.json
python run_experiment.py --method jo-pso --map data/benchmark_maps/S1-F01.json --cuda-lib ./libuav_eligibility.so
```

## License

This project is released under the [MIT License](LICENSE).
