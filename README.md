# A Bi-Level Neural-guided Path Integral Framework for Real-Time Full-Horizon Signal Temporal Logic

![Python](https://img.shields.io/badge/python-3.10-blue)
![CUDA](https://img.shields.io/badge/CUDA-12-green)
![OS](https://img.shields.io/badge/OS-Ubuntu%2022.04%20%2F%2024.04-orange)

## 📖 Introduction

This repository presents a novel bi-level control framework designed for complex autonomous navigation tasks subject to **Signal Temporal Logic (STL)** specifications in complex environments. 

Rather than treating high-level planning and low-level control as isolated modules, our architecture tightly couples a low-frequency Reinforcement Learning (RL) planner with a high-frequency Model Predictive Path Integral (MPPI) controller, utilizing an innovative bi-level, constraint-satisfaction approach.

### 🌟 Core Architecture & Innovations:

* **High-Level Planner:** Acting as the high-level planner, the algorithm samples the optimal arrival time points for various sub-target regions at the initial stage of the task. It simultaneously generates a reference trajectory in real time to guide the low-level system.
* **Low-Level Controller:** To strictly satisfy the temporal logic requirements defined by STL, the low-level controller constructs two distinct Time-Varying constraints:
  1. A time-varying constraint based on the sub-target arrival time points optimized by the high-level RL planner.
  2. A time-varying constraint based on the final deadline specified by the overall task requirements.
* **Guided MPPI for High-Efficiency Sampling:** A known bottleneck of standard MPPI is its sampling inefficiency in complex spaces. Our framework utilizes the reference trajectory provided by the high-level RL planner to actively guide and bias the MPPI's sampling distribution. This significantly enhances the sampling efficiency and computational real-time performance of the low-level controller.

## 🎥 Demonstration

*Watch the robot execute dynamic overtaking maneuvers among target vehicles with varying speeds using our hierarchical framework:*

https://github.com/user-attachments/assets/7401dfcf-27c4-434a-815d-17efebcf354a

*(Note: If the video does not render in your Markdown viewer, please find the source file in the `./assets/` directory.)*

## ⚙️ Prerequisites

The framework relies heavily on GPU acceleration for real-time MPPI sampling. The codebase has been extensively tested on the following configuration:

* **OS:** Ubuntu 22.04 / 24.04
* **Hardware:** NVIDIA GPU (Tested on GeForce RTX 3070 Ti Laptop and RTX 5060 Laptop)
* **NVIDIA Driver:** supporting CUDA 12.9 (tested: 580.159, 595.99)
* **CUDA Version:** 12, installed by `environment.yml` as pip wheels (no system CUDA toolkit needed)
* **Python:** 3.10

The STL-RT-RRT* baseline (`rrt.py`) runs on the CPU only.

## 🛠️ Installation

Follow these steps to clone the repository and set up the required Conda environment:

```bash
# 1. Clone the repository
git clone https://github.com/yuanchen798/STL-BiNPI.git
cd STL-BiNPI

# 2. Create and activate the Conda environment
conda env create -f environment.yml
conda activate stlbi

# 3. Quick Start
cd simulation_overtake_fast
python rlmppi.py --seed 0
```

The trajectory and CBF plots are written to `results/rlmppi_tt.pdf` and `results/rlmppi_tc.pdf`, the statistics of the run (STL robustness, success, goal-reaching times, computation frequency) are printed to the terminal; with `--video` the run is also saved as `results/rlmppi.mp4`.

## 🗺️ Scenarios

Every scenario is a self-contained folder `simulation_<name>/`; the scripts are run from inside it.

**Benchmarks of the paper**

| Folder | Task | Paper |
| --- | --- | --- |
| `simulation_reach_avoid_ordered9` | Reach-avoid task with 9 ordered obstacles | One |
| `simulation_reach_avoid_ordered13` | Reach-avoid task with 13 ordered obstacles | Two |
| `simulation_reach_avoid_disordered` | Reach-avoid task with disordered obstacles | Three |
| `simulation_overtake_slow` | Overtaking, homogeneous-speed vehicles | Four |
| `simulation_overtake_normal` | Overtaking, partially heterogeneous-speed vehicles | Five |
| `simulation_overtake_fast` | Overtaking, fully heterogeneous-speed vehicles | Six |
| `simulation_maze_simple` | Static maze | Seven |
| `simulation_maze_singledyn` | Maze with 1 dynamic obstacle | Eight |
| `simulation_maze_dualdyn` | Maze with 2 dynamic obstacles | Nine |

**Additional tasks**

| Folder | Task |
| --- | --- |
| `simulation_reach_avoid_until_stay` | Until / stay variant of One: avoid G1 until G0 is reached, then reach and stay in G1 for 5 s, then G2 |
| `simulation_overtake_until_stay` | Until / stay variant of Five: right lane until N0, stay in G0 for 2 s, G1, right lane until N2, stay in G2 for 2 s, G3 |
| `simulation_maze_until_stay` | Until / stay variant of Eight: avoid G1 until G0 is reached, then reach and stay in G1 for 5 s, then G2 |
| `simulation_overtake_fufg` | Nested-Until variant of the overtaking until / stay task |
| `simulation_vehicle_FandGF` | Ring road with a cross and four moving vehicles: four pairs of regions to be visited together, one region to be revisited at least every 16 s |
| `simulation_vehicle_GFGorG` | Charging on the same map: three work stays at fixed times, a 4 s charge at any of four chargers within every 20 s |
| `simulation_vehicle_GorFGor` | Charging on the same map, every term a choice between regions: stays at one of two work points, 4 s charges at any of four chargers |

## ▶️ Running the Evaluation

**Scripts**

| Script | Method | Scenarios |
| --- | --- | --- |
| `rlmppi.py` | STL-BiNPI: high-level planner and guided MPPI | all |
| `rl.py` | High-level planner alone | all |
| `mppi.py` | Low-level controller alone (no planner) | all |
| `logmppi.py` | Log-MPPI baseline | benchmarks, until / stay tasks, `overtake_fufg` |
| `rl_tgpo.py` | TGPO baseline | benchmarks, until / stay tasks |
| `rrt.py` | STL-RT-RRT* baseline (CPU) | benchmarks |

**Options**

| Option | Meaning | Scripts | Scenarios |
| --- | --- | --- | --- |
| `--seed K` | Initial state and random keys (the same seed gives the same initial state for every method) | all | all |
| `--video` | Also save the run as an MP4 | all | all |
| `--noa V` | Action noise: Gaussian with std sqrt(V) · (1 rad/s, 4 m/s²) on the commanded (ω, a) | `rlmppi.py`, `rl.py`, `mppi.py` | all |
| `--nop V` | Process noise: Gaussian with std sqrt(V) · (0.04 m, 0.04 m, 0.02 rad, 0.08 m/s) on (x, y, θ, v) per 0.02 s step | `rlmppi.py`, `rl.py`, `mppi.py` | all |
| `--ramppi` | Risk-aware MPPI: CVaR of the safety violation under the `--noa` / `--nop` noise | `rlmppi.py`, `mppi.py` | all |
| `--filter` | Three-level feasibility check on the MPPI output | `rlmppi.py` | all |
| `--cand` | MPPI also weighs three noise-free candidates: its current sequence and the planner's actions, as planned and shifted to now | `rlmppi.py` | all |
| `--ckpt finetune_nop` | High-level planner fine-tuned under process noise | `rlmppi.py`, `rl.py` | benchmarks |
| `--ood` | High-level planner of another scenario (static maze, or the ordered reach-avoid task) | `rlmppi.py`, `rl.py` | `maze_singledyn`, `maze_dualdyn`, `reach_avoid_until_stay` |
| `--window D` | A goal counts when reached within ±D RL steps of its planned time; use with the planner trained this way: `--ckpt window_w5 --window 5` or `--ckpt window_w20 --window 20` | `rlmppi.py`, `rl.py` | `reach_avoid_disordered` |
| `--chargers C1 C2` | Chargers of the two charges (default: MPPI picks) | `mppi.py` | `vehicle_GFGorG` |
| `--plan W1,C1,W2,C2,W3` | One region per term (default: MPPI picks) | `mppi.py` | `vehicle_GorFGor` |

**Output.** Each script writes its plots to `results/<script>_tt.pdf` (trajectory) and `results/<script>_tc.pdf` (CBF values, not for `logmppi.py` and `rrt.py`), `_v_t` / `_v_c` in the reach-avoid scenarios, and with `--video` the MP4 to `results/<script>.mp4`. A new run of the same script overwrites them. The statistics of the run are printed to the terminal.

**Examples**

```bash
cd simulation_maze_dualdyn
python rlmppi.py --seed 3 --video                                   # STL-BiNPI, with a video
python rlmppi.py --seed 3 --nop 0.2 --ramppi --ckpt finetune_nop    # process noise, risk-aware MPPI, fine-tuned planner
python rl.py --seed 3 --ood                                         # planner of the static maze alone
python rrt.py --seed 3                                              # STL-RT-RRT* baseline
```

## 📦 Pretrained Models

The weights are in `RLtrain/` of each scenario:

| File | Model | Loaded by |
| --- | --- | --- |
| default model (`final.msgpack` in the additional tasks) | High-level planner | `rlmppi.py`, `rl.py` |
| `finetune_nop.msgpack` | High-level planner fine-tuned under process noise (benchmarks) | `--ckpt finetune_nop` |
| `window_w5.msgpack`, `window_w20.msgpack` | High-level planners trained with a goal time window of ±5 / ±20 RL steps (`reach_avoid_disordered`) | `--ckpt window_w5`, `--ckpt window_w20` |
| `tgpo_baseline.msgpack` | TGPO baseline | `rl_tgpo.py` |

## 📁 Project Structure

```text
STL-BiNPI/
├── simulation_<scenario>/             # one folder per scenario (see Scenarios)
├── assets/                            # Media assets (e.g., demo videos)
└── environment.yml                    # Conda environment configuration
```

Inside a scenario folder:

```text
simulation_<scenario>/
├── rlmppi.py, rl.py, mppi.py          # STL-BiNPI, high-level planner alone, low-level controller alone
├── logmppi.py, rl_tgpo.py, rrt.py     # baselines (where available)
├── animation.py                       # plots and videos
├── spec.py                            # STL specification (some of the additional tasks)
├── MPPI/                              # low-level controller: dynamics, CBF constraints, MPPI (log_mppi.py: Log-MPPI)
├── RLtrain/                           # high-level planner: network, task logic, time sampling, weights
├── TGPO/                              # TGPO baseline (where available)
├── RRT/                               # STL-RT-RRT* baseline (where available)
└── results/                           # outputs, created by the first run
```
