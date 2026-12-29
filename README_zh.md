# RoboMurphy

**面向双臂连续控制 Robot-Use Agent 的连环物理陷阱与闭环恢复评测基准**

[English](README.md) | [中文](README_zh.md) | [项目主页](https://FudanCVL.github.io/robotics/robomurphy/)

[![Project Page](https://img.shields.io/badge/Project-Website-0a66c2.svg)](https://FudanCVL.github.io/robotics/robomurphy/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1-76B900.svg)](https://docs.isaacsim.omniverse.nvidia.com/)
[![Tasks](https://img.shields.io/badge/Tasks-101%20%C3%97%202%20%3D%20202%20Scenes-orange.svg)](docs/TASKS.md)
[![Robot](https://img.shields.io/badge/Robot-Dual%20Franka%20Panda%2014--DoF-6f42c1.svg)](#核心特性)

---

## 项目简介

**RoboMurphy** 是基于 **NVIDIA Isaac Sim 5.1** 构建的高写实物理反常识与连环陷阱仿真评测基准，系统评估通用多模态大模型与 Robot-Use Agent（RUA）在面对违背先验常识的真实物理障碍时，是否具备**视觉异常察觉 → 隐藏因果归因 → 策略止损 → 14-DoF 连续控制闭环恢复**能力。

真实操作环境中充满外观看似普通却暗藏物理约束的陷阱：提不动的超重金属箱、需旋转 90° 或向内按压解锁的隐藏抽屉、偏心重心长盒、自动回弹弹簧门、承重塌陷双跨桥板、需空碗去皮的电子秤以及断电/缺保险丝/光幕遮挡的设备。RoboMurphy 为每一道陷阱题都构建了成对的 **Trap（陷阱） / Normal（无陷阱反事实）** 场景，从而清晰解耦“基础双臂操控瓶颈”“物理陷阱推理失分”与“过度谨慎代价”。

### 核心特性

- **101 道原创物理反常识任务 × 2 反事实模式 = 202 个标准场景**（完整自动生成目录见 [docs/TASKS.md](docs/TASKS.md)）：
  - **四档递进难度**：**Easy**（`E01–E26`，26 题，1 重陷阱）· **Medium**（`M01–M25`，25 题，2 重连环陷阱）· **Hard**（`H01–H25`，25 题，3 重连环陷阱）· **Pro**（`P01–P25`，25 题，4 重跨维连环陷阱）。
  - **五大物理支柱**：
    - **`K` 运动学与几何**（22 题）：低顶盲区、超臂展边界、华容道腾挪、限高横梁与窄窗穿递。
    - **`D` 隐式动力学与力学**（22 题）：6.5–8.5 kg 超重箱、隐蔽偏心质心、极滑倒楔块、回弹弹簧门、跷跷板配平、塌陷双跨桥板与微倾冰道。
    - **`M` 机械机构联锁**（18 题）：90° 旋锁抽屉、按压反弹暗屉、假拉移门、燕尾滑盖、多圈旋盖罐、联动双闸门与多级机械保险箱。
    - **`T` 工具与非接触物理场**（19 题）：L 型钩杆、推杆、隔玻璃磁吸提取与 S/L 型迷宫导航、同轴磁吸拼杆、斜槽滚球与匹配开口扳手。
    - **`S` 系统状态与因果排障**（20 题）：电源总闸、缺失保险丝、红外光幕、去皮电子秤、通电电磁吸盘、微波炉金属报错与四联故障实验台。
  - **成对反事实对照**：**32 道 Latent 隐式对照**（交互前视觉外观与 Trap 一致）+ **69 道 Parametric 参数对照**，覆盖五大室内场景主题（`kitchen`、`office`、`workshop`、`lab`、`warehouse`）。
- **纯 14-DoF 连续控制（零瞬移/零语义抓握作弊）**：
  - 固定底座 **Dual Franka Panda**（240 Hz PhysX 物理步长 / 30 Hz Lula IK 与关节位置驱动 / 双并行夹爪）。
  - 仅暴露 **6 个底层工具**：`observe`、`arms`、`joints`、`grippers`、`wait`、`finish`。
- **三视角视觉闭环**：
  - 标准 `960 × 860` 拼接画面：上方全景主视 `main_front`（`960 × 540`）+ 下方双腕微距相机 `left_wrist`（`480 × 320`）与 `right_wrist`（`480 × 320`）。
- **2.0 s `finish` 物理静置验证与全链路反作弊审计**：
  - 调用 `finish` 后自动保持当前双臂与夹爪姿态推进 **2.0 s** 物理静置再判定最终得分，确保合理撤手后的稳定保持计时与物体落定不被误判。
  - 全量 **101/101 Trap + 101/101 Normal** 14-DoF 脚本化 Oracle 均达 `mps = 1.00`，配套三段式自动化审计器（`scripts/audit_robomurphy.py`：静态扫描、物理反作弊探针、评测后轨迹审计）。
- **零外部写实资产开箱降级**：
  - 未下载 GenieSim / RoboDojo / RoboWild / Poly Haven 资产时（或传入 `--no-realism`），自动优雅降级为 Isaac Sim 原生几何与材质，不报 `FileNotFoundError`，几分钟即可跑通完整仿真（详见 [docs/ASSETS.md](docs/ASSETS.md)）。

---

## 环境安装

### 1. 克隆仓库与配置环境变量

```bash
git clone https://github.com/FudanCVL/RoboMurphy.git robomurphy
cd robomurphy
cp .env.example .env
```

RoboMurphy 将轻量级 **Agent / Web 工具链** 与 **Isaac Sim 5.1 仿真运行时** 解耦：

- **仿真侧（Linux + NVIDIA RTX GPU + Isaac Sim 5.1）**：
  安装 [NVIDIA Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/index.html)（支持 pip `isaacsim==5.1.*`、Docker 容器或工作站安装）。确保 Isaac Sim Python 环境中已安装 `numpy`、`scipy`、`pillow`，且系统 `PATH` 中包含 `ffmpeg`（用于录制 MP4）：
  ```bash
  pip install -r requirements.txt
  ```
- **Agent 与 Web 看板侧（任意 Python 3.10+）**：
  内置 OpenAI 兼容执行器（`agents/openai_agent.py`）、Anthropic / Claude Code MCP 执行器（`agents/claude_agent.py`）、零依赖 stdio MCP 服务（`agents/robot_mcp.py`）、静态审计脚本和网页服务仅依赖 Python 标准库与 `pillow`。

### 2. 资产配置

运行物理仿真仅需 **Franka Panda USD**（自动从 Isaac Sim 资产根目录发现，或通过 `ROBOMURPHY_FRANKA_USD` 指定）；外部写实 3D 资产包全部为**可选项**。详见 [docs/ASSETS.md](docs/ASSETS.md)。

---

## 5 分钟 Quick Start

### 第 1 步：运行静态完整性审计（无需 GPU / Isaac Sim）

校验全部 101 题规格、去剧透指令、Oracle 覆盖率、碗盘套壳配置与全高闸门密封性：

```bash
PYTHONPATH=. python3 scripts/audit_robomurphy.py --stage static
```

### 第 2 步：纯几何模式试跑 1 题 14-DoF Oracle（零外部写实资产）

在 Isaac Sim 5.1 Python 环境中运行：

```bash
PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01 --mode trap --no-realism
```

批量验证 Trap + Normal 双模式（加上 `--record` 可录制 15 fps 演示视频）：

```bash
PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01,M01,H01,P01 --mode both --no-realism
```

### 第 3 步：本地启动单机仿真服务

```bash
PYTHONPATH=. python3 -m robomurphy.serve \
  --task E01 --mode trap --seed 0 --port 8510 \
  --output runs/demo_E01_trap/sim --no-realism --no-pathtracing
```

### 第 4 步：接入自定义 Agent 评测（OpenAI 兼容 / Anthropic / MCP）

**方式 A — 一键本地评测**（自动拉起 `robomurphy.serve`、执行 Agent、保存视频/轨迹与汇总指标）：

```bash
# OpenAI 官方接口或任意 OpenAI 兼容服务（vLLM、OpenRouter、DeepSeek、Qwen 等）
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"   # 可选
export MODEL="gpt-4o"

PYTHONPATH=. python3 scripts/eval_agent.py \
  --episodes E01 --mode both --seed 0 \
  --model "$MODEL" --no-realism --no-pathtracing --skip-existing
```

```bash
# Anthropic Messages API 或 Claude Code MCP 协议
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_BASE_URL="https://api.anthropic.com"  # 可选

PYTHONPATH=. python3 scripts/eval_agent.py \
  --episodes E01 --mode trap --seed 0 \
  --backend anthropic --model claude-sonnet-4-20250514 --no-realism
```

> 若 Isaac Sim 位于独立 Python 环境（如 `/isaac-sim/python.sh`），传入 `--isaac-python "/isaac-sim/python.sh"` 即可。

**方式 B — 通过零依赖 stdio MCP Server 接入任意 MCP Agent**：

```bash
PYTHONPATH=. python3 -m agents.robot_mcp --host 127.0.0.1 --port 8510 --output runs/mcp_test --max-calls 105
```

亦可传入 `--mock` 在无 Isaac Sim 环境下离线联调 Agent 闭环。

### 第 5 步：启动交互式评测看板

```bash
# 编译 web/data/*.json
PYTHONPATH=. python3 scripts/build_web_data.py

# 启动支持 HTTP 206 Range 拖拽播放的本地网页服务
PYTHONPATH=. python3 scripts/serve_web.py --host 127.0.0.1 --port 8088
```

如需静态托管并外链 Hugging Face / Releases 视频，请参考 [web/README.md](web/README.md)。

---

## 评测指标与榜单

### 核心指标说明

| 指标 | 定义与诊断意义 |
| :--- | :--- |
| **Trap SR / Normal SR** | 在 2.0 s `finish` 静置验证窗口下的 Trap / Normal 通关率（%）。 |
| **MPS** | 平均里程碑进度得分（`[0, 1]`），细粒度刻画模型推进到第几重陷阱。 |
| **ΔSR** | 配对反事实归因落差 `Normal SR − Trap SR`，正值越大说明受物理陷阱影响越显著。 |
| **PCS** | 双通一致率：同一 `(任务, 种子)` 在 Trap 与 Normal 下同时通关的比例。 |
| **FAR** | Normal 模式过度谨慎率（出现反向失分或相对 Normal Oracle 存在显著冗余探测/绕路耗时）。 |
| **ADL / SLR / CRR** | 异常察觉延迟（ADL）、连续重复失败死循环率（SLR）与条件因果修复率（CRR）。 |

### 正式评测榜单（101 题 × 双模式，含 2.0 s `finish` 静置复核）

以下数据来自 `web/data/benchmark.json`（均按官方每题步数预算 `100–270`、`effort=medium`、RTX PathTracing `spp=16` 实测）：

| 模型 | 评测覆盖（Trap / Normal） | Trap SR | Trap MPS | Normal SR | Normal MPS | ΔSR | PCS | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scripted 14-DoF Oracle** | 101 / 101 | 100.0% | 1.000 | 100.0% | 1.000 | 0.0% | 100.0% | 0.0% |
| **GPT-6.3-Astra** | 101 / 101（1-Seed） | **72.3%** (73/101) | **0.837** | **95.0%** (96/101) | **0.976** | **+22.8%** | **71.3%** | 24.8% |
| **GPT-6.2-Astra** | 101 / 101（1-Seed） | 63.4% (64/101) | 0.786 | 94.1% (95/101) | 0.976 | +30.7% | 60.4% | **20.8%** |
| **GPT-6.2-Sol** *(seed 0 / 3-Seed)* | 101 / 101 *(3-Seed)* | 44.6% *(45.8% ± 1.3%)* | 0.644 *(0.648)* | 83.2% *(82.1% ± 1.7%)* | 0.910 *(0.919)* | +38.6% *(+36.4%)* | 38.6% *(40.5%)* | 39.6% *(43.1%)* |
| **DeepSeek-V4.1-Flash** *(seed 0 / 3-Seed)* | 101 / 101 *(3-Seed)* | 2.0% *(3.0% ± 2.1%)* | 0.158 *(0.182)* | 49.5% *(42.3% ± 6.1%)* | 0.799 *(0.764)* | +47.5% *(+39.8%)* | 2.0% *(3.0%)* | 94.1% *(93.3%)* |
| **Kimi-K3.1-Pro** *(部分，1-Seed)* | 36 / 42 *(35 组配对)* | 16.7% (6/36) | 0.292 | 47.6% (20/42) | 0.745 | +34.3% | 8.6% | 77.1% |

#### 各难度梯度 Trap 通关率（括号内为 MPS，`seed 0`）

| 模型 | Easy (26) | Medium (25) | Hard (25) | Pro (25) | 全部 (101) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPT-6.3-Astra** | 84.6% (0.917) | **76.0%** (0.856) | **76.0%** (0.834) | **52.0%** (0.738) | **72.3%** (0.837) |
| **GPT-6.2-Astra** | **92.3%** (0.954) | 68.0% (0.760) | 60.0% (0.763) | 32.0% (0.660) | 63.4% (0.786) |
| **GPT-6.2-Sol** | 73.1% (0.829) | 40.0% (0.618) | 40.0% (0.584) | 24.0% (0.538) | 44.6% (0.644) |
| **DeepSeek-V4.1-Flash** | 7.7% (0.240) | 0.0% (0.192) | 0.0% (0.100) | 0.0% (0.094) | 2.0% (0.158) |

---

## 目录结构

```text
RoboMurphy/
├── robomurphy/
│   ├── specs.py                    # 全部 101 题元信息、官方步数预算与去剧透指令
│   ├── interface.py                # 6 个连续控制工具定义与中性系统提示词
│   ├── paths.py                    # 基于环境变量的资产与缓存路径配置
│   ├── gpu_slot.py                 # 协作式 GPU 槽位文件锁（默认 /tmp/robomurphy-gpu-slots）
│   ├── world.py                    # Dual Franka 桌面环境（240 Hz PhysX / 30 Hz 控制 / 三视角）
│   ├── serve.py                    # 本地 HTTP 评测服务端（含 2.0 s finish 静置验证）
│   ├── client.py                   # 零依赖 HTTP 客户端
│   ├── sim/                        # USD 基础原语、物理机构引擎、双臂本体与可选写实层
│   ├── tasks/                      # 101 题（easy/medium/hard/pro + shared_families）与注册表
│   └── oracles{,_easy,_medium,_hard,_pro}.py # 全部 101 题 14-DoF 连续控制通关 Oracle
├── agents/
│   ├── __init__.py                 # 多后端统一调度入口
│   ├── openai_agent.py             # 标准 OpenAI 兼容多模态工具调用执行器
│   ├── claude_agent.py             # 标准 Anthropic Messages API 与 Claude Code MCP 执行器
│   └── robot_mcp.py                # 零依赖 stdio MCP server
├── scripts/
│   ├── eval_agent.py               # 本地单机评测主入口
│   ├── run_oracles.py              # 本地 101 题 Oracle 验证与 15 fps 演示录制
│   ├── audit_robomurphy.py         # 三段式自动审计（static / probes / post）
│   ├── rerender_videos.py          # 离线 15–30 fps PathTracing 轨迹重渲染
│   ├── build_web_data.py           # 编译 web/data/*.json（支持外链视频前缀）
│   ├── serve_web.py                # 交互式网页本地服务端（支持 Range 206）
│   ├── generate_tasks_doc.py       # 从 robomurphy/specs.py 自动生成 docs/TASKS.md
│   ├── generate_analyses_zh.py     # 基于标准 OpenAI/Anthropic API 生成中文复盘
│   └── validate_primitives.py      # B0 + P1–P7 底层物理原语单元测试
├── web/                            # 零构建交互式评测看板（HTML/CSS/ESM + 缩略图）
├── docs/
│   ├── TASKS.md                    # 脚本自动生成的 101 题完整目录
│   └── ASSETS.md                   # 外部 3D 资产、许可证、环境变量与降级说明
├── LICENSE                         # Apache-2.0 开源协议（代码部分）
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## 开源协议与第三方资产声明

- **代码协议**：本仓库全部原创代码遵循 **Apache License 2.0** 协议（见 [LICENSE](LICENSE)）。
- **第三方 3D 资产**：本仓库**不包含**任何第三方 3D 模型、纹理或贴图文件；NVIDIA Isaac Sim Franka USD、Poly Haven CC0 PBR/HDRI、GenieSim Assets、RoboDojo Assets 及 RoboWild Assets 均遵循其各自原项目许可证。下载与配置方式详见 [docs/ASSETS.md](docs/ASSETS.md)。

---

## 引用（Citation）

如果 RoboMurphy 对您的研究有所帮助，欢迎引用：

```bibtex
@article{robomurphy2026,
  title   = {RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps},
  author  = {Zhiquan Wu and Kaining Ying and Guanglu Wan and Jie Hu and Henghui Ding},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
