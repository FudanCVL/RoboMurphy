# RoboMurphy

**Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps**

[English](README.md) | [中文](README_zh.md) | [Project Website](https://FudanCVL.github.io/robotics/robomurphy/)

[![Project Page](https://img.shields.io/badge/Project-Website-0a66c2.svg)](https://FudanCVL.github.io/robotics/robomurphy/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1-76B900.svg)](https://docs.isaacsim.omniverse.nvidia.com/)
[![Tasks](https://img.shields.io/badge/Tasks-101%20%C3%97%202%20%3D%20202%20Scenes-orange.svg)](docs/TASKS.md)
[![Robot](https://img.shields.io/badge/Robot-Dual%20Franka%20Panda%2014--DoF-6f42c1.svg)](#key-highlights)

---

## Overview

**RoboMurphy** is a physics-grounded benchmark in **NVIDIA Isaac Sim 5.1** designed to evaluate whether general-purpose Robot-Use Agents (RUAs) and vision-language models can **detect unexpected physical failures**, **diagnose hidden causal constraints**, and **recover through closed-loop 14-DoF continuous control**.

Real environments violate naive visual priors: payloads too heavy to lift, drawers locked by rotary handles or push-to-open latches, lids pinned by bolts, scales requiring empty-bowl taring, bridges that collapse under load, and appliances disconnected from power. RoboMurphy systematically pairs **1 to 4 chained physical traps** with a **trap-free counterfactual** so evaluation cleanly separates physical reasoning failures from baseline manipulation errors and over-caution.

### Key Highlights

- **101 Original Tasks × 2 Counterfactual Modes = 202 Scenes** ([full auto-generated catalog](docs/TASKS.md)):
  - **4 Progressive Tiers**: **Easy** (`E01–E26`, 26 tasks, 1 trap) · **Medium** (`M01–M25`, 25 tasks, 2 traps) · **Hard** (`H01–H25`, 25 tasks, 3 traps) · **Pro** (`P01–P25`, 25 tasks, 4 traps).
  - **5 Physical Pillars**:
    - **`K` Kinematics & Geometry** (22 tasks): overhang clearances, workspace reach limits, Klotski sliding bays, height-limited gates.
    - **`D` Implicit Dynamics & Stability** (22 tasks): unliftable 6.5–8.5 kg payloads, eccentric centers of mass, oiled tapered blocks, spring doors, seesaws, collapsible bridges, tilted ice lanes.
    - **`M` Articulated Mechanisms & Interlocks** (18 tasks): rotary-lock & push-to-open drawers, disguised sliding doors, dovetail lids, multi-turn screw jars, linked opposing shutters, multi-stage lockboxes.
    - **`T` Tools & Non-Contact Fields** (19 tasks): L-hooks, push rods, through-glass magnetic extraction/mazes, coaxial magnetic rod coupling, gravity chutes, matched open-end wrenches.
    - **`S` System State & Causality** (20 tasks): power breakers, missing fuses, optical light curtains, tare-weighing spring scales, electromagnetic chucks, microwave metal faults, multi-fault lab stations.
  - **Counterfactual Pairs**: **32 Latent-Identical** pairs (visually indistinguishable prior to physical contact) + **69 Parametric-Matched** pairs across **5 indoor themes** (`kitchen`, `office`, `workshop`, `lab`, `warehouse`).
- **Pure 14-DoF Continuous Control (Zero Teleport Shortcuts)**:
  - Fixed-base **Dual Franka Panda** (240 Hz PhysX, 30 Hz Lula IK & joint drives, parallel grippers).
  - Only **6 low-level tools**: `observe`, `arms`, `joints`, `grippers`, `wait`, `finish`.
- **3-View Visual Closed Loop**:
  - Canonical `960 × 860` composite: top panoramic `main_front` (`960 × 540`) + bottom `left_wrist` (`480 × 320`) and `right_wrist` (`480 × 320`).
- **Fair Settlement & Anti-Cheat Hardening**:
  - **2.0 s `finish` Physical Settle Verification Window**: Calling `finish` holds current arm/gripper targets for 2.0 s before final evaluation so legitimate hands-off timers and settling complete cleanly.
  - **101/101 Trap + 101/101 Normal Scripted 14-DoF Oracles** (`mps = 1.00`) and a 3-stage automated auditor (`scripts/audit_robomurphy.py`: static checks, physics anti-cheat probes, and post-eval trajectory audit).
- **Zero-Asset Fallback & Photorealistic Mode**:
  - Runs out of the box with native Isaac Sim geometry (`--no-realism` or when optional 3D packs are absent), and scales seamlessly to full GenieSim/RoboDojo/RoboWild rooms + 4K HDRI + RTX PathTracing ([see `docs/ASSETS.md`](docs/ASSETS.md)).

---

## Installation

### 1. Clone and Set Up Python Environment

```bash
git clone https://github.com/FudanCVL/RoboMurphy.git robomurphy
cd robomurphy
cp .env.example .env
```

RoboMurphy separates lightweight **agent/web tooling** from the **Isaac Sim 5.1 physics runtime**:

- **Simulation Environment (Linux + NVIDIA RTX GPU + Isaac Sim 5.1)**:
  Install [NVIDIA Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/index.html) (via pip `isaacsim==5.1.*`, container, or workstation install). Ensure `numpy`, `scipy`, and `pillow` are available in the Isaac Sim Python environment, and `ffmpeg` is on `PATH` for MP4 recording:
  ```bash
  pip install -r requirements.txt
  ```
- **Agent & Web Environment (Any Python 3.10+)**:
  The built-in OpenAI-compatible agent (`agents/openai_agent.py`), Anthropic / Claude Code MCP agent (`agents/claude_agent.py`), stdio MCP server (`agents/robot_mcp.py`), static auditor, and interactive web server use only the Python standard library + `pillow`.

### 2. Configure Assets

Only the **Franka Panda USD** model is required for simulation (auto-discovered from Isaac Sim's asset root or set via `ROBOMURPHY_FRANKA_USD`). All external photorealistic packs (GenieSim, RoboDojo, RoboWild, Poly Haven HDRI/PBR) are **optional** and degrade gracefully to native Isaac Sim geometry when absent. See [docs/ASSETS.md](docs/ASSETS.md) for full details.

---

## 5-Minute Quick Start

### Step 1: Run Static Integrity Audit (No GPU / Isaac Sim Required)

Verify all 101 task specs, spoiler-free instructions, oracle coverage, dish skinning overrides, and full-height door seals:

```bash
PYTHONPATH=. python3 scripts/audit_robomurphy.py --stage static
```

### Step 2: Verify 1 Task with the 14-DoF Scripted Oracle (Zero External Realism Assets)

Run inside your Isaac Sim 5.1 Python environment in fast pure-geometry mode:

```bash
PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01 --mode trap --no-realism
```

To verify both Trap and Normal modes across a subset or all 101 tasks (or record 15 fps videos with `--record`):

```bash
PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01,M01,H01,P01 --mode both --no-realism
```

### Step 3: Launch a Local Robot Evaluation Server

```bash
PYTHONPATH=. python3 -m robomurphy.serve \
  --task E01 --mode trap --seed 0 --port 8510 \
  --output runs/demo_E01_trap/sim --no-realism --no-pathtracing
```

### Step 4: Evaluate Any Agent (OpenAI-Compatible, Anthropic, or MCP)

**Option A — One-command local evaluation** (automatically starts `robomurphy.serve`, drives the agent, saves video + verdict + summary):

```bash
# OpenAI or any OpenAI-compatible endpoint (vLLM, OpenRouter, DeepSeek, Qwen, etc.)
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional
export MODEL="gpt-4o"

PYTHONPATH=. python3 scripts/eval_agent.py \
  --episodes E01 --mode both --seed 0 \
  --model "$MODEL" --no-realism --no-pathtracing --skip-existing
```

```bash
# Anthropic Messages API or Claude Code MCP harness
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_BASE_URL="https://api.anthropic.com"  # optional

PYTHONPATH=. python3 scripts/eval_agent.py \
  --episodes E01 --mode trap --seed 0 \
  --backend anthropic --model claude-sonnet-4-20250514 --no-realism
```

> If Isaac Sim lives in a separate Python interpreter (e.g., `/isaac-sim/python.sh`), pass `--isaac-python "/isaac-sim/python.sh"` to `scripts/eval_agent.py`.

**Option B — Connect any custom MCP agent** via the zero-dependency stdio MCP server:

```bash
PYTHONPATH=. python3 -m agents.robot_mcp --host 127.0.0.1 --port 8510 --output runs/mcp_test --max-calls 105
```

You can also test any agent loop offline without Isaac Sim using `--mock`.

### Step 5: Launch the Interactive Benchmark Explorer

```bash
# Build web/data/*.json from runs/ and web/content/
PYTHONPATH=. python3 scripts/build_web_data.py

# Serve locally with HTTP 206 Range seeking
PYTHONPATH=. python3 scripts/serve_web.py --host 127.0.0.1 --port 8088
```

See [web/README.md](web/README.md) for static hosting with external video URLs (Hugging Face Datasets / GitHub Releases).

---

## Evaluation Metrics & Leaderboard

### Core Metrics

| Metric | Definition |
| :--- | :--- |
| **Trap SR / Normal SR** | Binary task success rate (%) under the 2.0 s post-`finish` physical settle window. |
| **MPS** | Mean Milestone Progress Score in `[0, 1]`, capturing partial progress across multi-stage trap chains. |
| **ΔSR** | Counterfactual attribution gap `Normal SR − Trap SR` on matched `(task, seed)` pairs. |
| **PCS** | Paired Consistency Score: fraction of matched pairs solved in **both** Trap and Normal modes. |
| **FAR** | False-Alarm / Over-Caution Rate on Normal episodes (reverse gap or excessive probing/detour time vs. Normal oracle). |
| **ADL / SLR / CRR** | Anomaly Detection Latency (steps to pivot), Stubborn Looping Rate (≥ 3 repeated identical failed calls), Conditional Recovery Rate (`P(Solved | Detected)`). |

### Benchmark Results (101 Tasks × 2 Modes, 2.0 s `finish` Settle-Verified)

Results below are compiled from `web/data/benchmark.json` under official per-task call budgets (`100–270`), `effort=medium`, and RTX PathTracing (`spp=16`):

| Model | Coverage (Trap / Normal) | Trap SR | Trap MPS | Normal SR | Normal MPS | ΔSR | PCS | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scripted 14-DoF Oracle** | 101 / 101 | 100.0% | 1.000 | 100.0% | 1.000 | 0.0% | 100.0% | 0.0% |
| **GPT-6.3-Astra** | 101 / 101 (1-seed) | **72.3%** (73/101) | **0.837** | **95.0%** (96/101) | **0.976** | **+22.8%** | **71.3%** | 24.8% |
| **GPT-6.2-Astra** | 101 / 101 (1-seed) | 63.4% (64/101) | 0.786 | 94.1% (95/101) | 0.976 | +30.7% | 60.4% | **20.8%** |
| **GPT-6.2-Sol** *(seed 0 / 3-seed)* | 101 / 101 *(3-seed)* | 44.6% *(45.8% ± 1.3%)* | 0.644 *(0.648)* | 83.2% *(82.1% ± 1.7%)* | 0.910 *(0.919)* | +38.6% *(+36.4%)* | 38.6% *(40.5%)* | 39.6% *(43.1%)* |
| **DeepSeek-V4.1-Flash** *(seed 0 / 3-seed)* | 101 / 101 *(3-seed)* | 2.0% *(3.0% ± 2.1%)* | 0.158 *(0.182)* | 49.5% *(42.3% ± 6.1%)* | 0.799 *(0.764)* | +47.5% *(+39.8%)* | 2.0% *(3.0%)* | 94.1% *(93.3%)* |
| **Kimi-K3.1-Pro** *(partial, 1-seed)* | 36 / 42 *(35 pairs)* | 16.7% (6/36) | 0.292 | 47.6% (20/42) | 0.745 | +34.3% | 8.6% | 77.1% |

#### Trap Success Rate (MPS) by Difficulty Tier (`seed 0`)

| Model | Easy (26) | Medium (25) | Hard (25) | Pro (25) | All (101) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPT-6.3-Astra** | 84.6% (0.917) | **76.0%** (0.856) | **76.0%** (0.834) | **52.0%** (0.738) | **72.3%** (0.837) |
| **GPT-6.2-Astra** | **92.3%** (0.954) | 68.0% (0.760) | 60.0% (0.763) | 32.0% (0.660) | 63.4% (0.786) |
| **GPT-6.2-Sol** | 73.1% (0.829) | 40.0% (0.618) | 40.0% (0.584) | 24.0% (0.538) | 44.6% (0.644) |
| **DeepSeek-V4.1-Flash** | 7.7% (0.240) | 0.0% (0.192) | 0.0% (0.100) | 0.0% (0.094) | 2.0% (0.158) |

---

## Repository Structure

```text
RoboMurphy/
├── robomurphy/
│   ├── specs.py                    # Authoritative metadata & spoiler-free instructions for all 101 tasks
│   ├── interface.py                # 6 continuous-control robot tools & neutral task prompt builder
│   ├── paths.py                    # Environment-driven asset & cache path configuration
│   ├── gpu_slot.py                 # Cooperative per-GPU file lock (/tmp/robomurphy-gpu-slots)
│   ├── world.py                    # Dual Franka tabletop world (240 Hz PhysX / 30 Hz control / 3 cameras)
│   ├── serve.py                    # Local HTTP evaluation server (with 2.0 s finish settle verification)
│   ├── client.py                   # Zero-dependency HTTP client for robomurphy.serve
│   ├── sim/
│   │   ├── primitives.py           # OpenUSD rigid bodies, joints, friction materials, emissive panels
│   │   ├── mechanics.py            # Physical mechanisms (latches, scales, magnetic fields, bridges, etc.)
│   │   ├── robot.py                # Dual Franka Panda 14-DoF articulation & Lula IK
│   │   ├── skinning.py             # Optional zero-physics-regression 3D visual skinning (graceful fallback)
│   │   └── realism.py              # Optional indoor rooms + 4K HDRI environment layer (graceful fallback)
│   ├── tasks/
│   │   ├── base.py / registry.py   # Task base class, hands-off verification, metrics, 101-task registry
│   │   ├── shared_families.py      # Shared parameterized cross-tier physical mechanism families
│   │   └── {easy,medium,hard,pro}.py # All 101 tasks × (Trap, Normal) = 202 scenes
│   └── oracles{,_easy,_medium,_hard,_pro}.py # 101/101 scripted 14-DoF continuous-control oracles
├── agents/
│   ├── __init__.py                 # Unified multi-backend dispatcher
│   ├── openai_agent.py             # Standard OpenAI-compatible multimodal tool-calling runner
│   ├── claude_agent.py             # Standard Anthropic Messages API & Claude Code MCP runner
│   └── robot_mcp.py                # Zero-dependency stdio MCP server exposing the 6 robot tools
├── scripts/
│   ├── eval_agent.py               # Local single-machine benchmark runner
│   ├── run_oracles.py              # Local 101-task oracle verifier & 15 fps video recorder
│   ├── audit_robomurphy.py         # 3-stage automated auditor (static / probes / post-eval)
│   ├── rerender_videos.py          # Offline 15-30 fps PathTracing trajectory re-renderer
│   ├── build_web_data.py           # Compiles web/data/*.json (supports external video CDN base URL)
│   ├── serve_web.py                # Local Range-enabled web server for the interactive explorer
│   ├── generate_tasks_doc.py       # Auto-generates docs/TASKS.md from robomurphy/specs.py
│   ├── generate_analyses_zh.py     # Generates synchronized timeline annotations via OpenAI/Anthropic API
│   └── validate_primitives.py      # Standalone B0 + P1-P7 physical primitive unit tests
├── web/                            # Zero-build interactive benchmark explorer (HTML/CSS/ESM + thumbs)
├── docs/
│   ├── TASKS.md                    # Auto-generated catalog of all 101 tasks
│   └── ASSETS.md                   # External 3D assets, licenses, env vars, and fallback guide
├── LICENSE                         # Apache-2.0 License (code)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## License & Third-Party Assets Notice

- **Code**: All source code in this repository is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
- **Third-Party 3D Assets**: External robot models, indoor scenes, 3D object meshes, PBR textures, and 4K HDRIs (NVIDIA Isaac Sim Franka USD, Poly Haven CC0, GenieSim Assets, RoboDojo Assets, RoboWild Assets) are **not included** in this repository and remain governed by their respective upstream licenses. Please review [docs/ASSETS.md](docs/ASSETS.md) before downloading or redistributing third-party assets.

---

## Citation

If you find RoboMurphy useful in your research, please cite:

```bibtex
@article{robomurphy2026,
  title   = {RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps},
  author  = {Zhiquan Wu and Kaining Ying and Guanglu Wan and Jie Hu and Henghui Ding},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
