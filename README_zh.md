<h1 align="center"><img src="docs/images/robomurphy.svg" width="40" height="40" align="middle" alt=""> RoboMurphy</h1>
<p align="center"><strong>机器人智能体在连环物理陷阱中的闭环恢复能力评测</strong></p>
<p align="center">
  Zhiquan Wu<sup>1</sup> · Kaining Ying<sup>1</sup> · Guanglu Wan<sup>2</sup> · Jie Hu<sup>2</sup> · Henghui Ding<sup>1,✉</sup><br>
  <sup>1</sup>复旦大学 · <sup>2</sup>美团
</p>
<p align="center">
  <a href="README.md">English</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/TASKS.md">任务目录</a> ·
  <a href="docs/ASSETS.md">仿真资产</a> ·
  <a href="web/README.md">本地看板</a> ·
  <a href="#评测结果">评测结果</a> ·
  <a href="#引用与许可">BibTeX</a>
</p>

**RoboMurphy** 评测机器人智能体能否在动作失败时察觉异常、推断背后的物理约束，并根据视觉反馈调整策略。智能体通过一台正面相机和两台腕部相机观察环境，在 Isaac Sim 5.1 中控制两台 Franka Panda 机械臂（共 14 个自由度）。

**目标相同，物理条件不同。** 每个任务都有普通（Normal）和陷阱（Trap）两种模式，**101 个任务**共构成 **202 个场景**。陷阱模式引入一至四重相互关联的物理约束，两种模式的成功率之差反映了这些约束对任务完成的影响。

| Easy · 1 重陷阱 | Medium · 2 重陷阱 | Hard · 3 重陷阱 | Pro · 4 重陷阱 |
| :---: | :---: | :---: | :---: |
| ![金属工具箱与黄色目标区](docs/images/E03.jpg) | ![载货升降台前方的红色限高横梁](docs/images/M25.jpg) | ![冷冻黄油块、铲斗、平铲和瓷盘](docs/images/H04.jpg) | ![黄色货箱与通向绿色目标区的两段桥面](docs/images/P24.jpg) |
| `E03` 超重工具箱 | `M25` 货台过梁 | `H04` 铲运黄油块 | `P24` 双跨运箱 |

## 快速开始

使用 Python 3.10 及以上版本检查任务定义，并确认每个任务都有参考控制器。这一步无需 GPU 或 Isaac Sim。

```bash
git clone https://github.com/FudanCVL/RoboMurphy.git
cd RoboMurphy
python3 -m scripts.audit_robomurphy --stage static
```

在配有 NVIDIA RTX 显卡的 Linux 机器上，进入 [Isaac Sim 5.1 的 Python 环境](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)，运行 E03 的两种模式。仿真需要 [Franka Panda USD 模型](docs/ASSETS.md)，其他场景资产可选。

```bash
python3 -m pip install -r requirements.txt
python3 -m scripts.run_oracles --tasks E03 --mode both --no-realism
```

两次运行的结果保存在 `runs/oracle_verify/oracle_summary.json`。加上 `--record` 可用 `ffmpeg` 录制视频，输出到 `runs/oracle_demos_15fps/`。

## 评测智能体

使用 OpenAI 兼容接口时，先设置环境变量 `OPENAI_API_KEY` 和 `MODEL`。自定义接口地址及 Anthropic、Claude Code 等[智能体后端](agents/)的配置见 [`.env.example`](.env.example)。

```bash
python3 -m scripts.eval_agent --episodes E03 --mode both --model "$MODEL" \
  --run-name toolbox --no-realism --no-pathtracing
```

脚本会自动启动仿真，将两种模式的分数汇总到 `runs/toolbox/summary.json`。将 `--episodes E03` 改为 `--episodes all` 即可评测全部 101 对场景。智能体调用 `finish` 后，仿真再运行 2 秒，按最终状态判分。

## 评测结果

同样的 101 个任务，GPT-6.3-Astra 在普通模式下完成了 **96 个**，在陷阱模式下完成了 **73 个**。下表使用随机种子 0 和 RTX 路径追踪（每像素 16 次采样）。平均里程碑进度（MPS）用 0 到 1 表示任务完成程度。

| 控制器 | Normal 成功率 | Trap 成功率 | Trap MPS |
| :--- | ---: | ---: | ---: |
| 脚本参考控制器 | 100.0% | 100.0% | 1.000 |
| GPT-6.3-Astra | 95.0% | **72.3%** | **0.837** |
| GPT-6.2-Astra | 94.1% | 63.4% | 0.786 |
| GPT-6.2-Sol | 83.2% | 44.6% | 0.644 |
| DeepSeek-V4.1-Flash | 49.5% | 2.0% | 0.158 |

<details>
<summary>按难度查看 Trap 成功率及补充实验</summary>

| 模型 | Easy（26 题） | Medium（25 题） | Hard（25 题） | Pro（25 题） |
| :--- | ---: | ---: | ---: | ---: |
| GPT-6.3-Astra | 84.6% | 76.0% | 76.0% | 52.0% |
| GPT-6.2-Astra | 92.3% | 68.0% | 60.0% | 32.0% |
| GPT-6.2-Sol | 73.1% | 40.0% | 40.0% | 24.0% |
| DeepSeek-V4.1-Flash | 7.7% | 0.0% | 0.0% | 0.0% |

在三个随机种子下，GPT-6.2-Sol 和 DeepSeek-V4.1-Flash 的 Trap 平均成功率分别为 45.8% ± 1.3% 和 3.0% ± 2.1%。Kimi-K3.1-Pro 仅完成部分评测，Trap 成功 6/36，Normal 成功 20/42。

</details>

## 引用与许可

```bibtex
@misc{robomurphy2026,
  title  = {{RoboMurphy}: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps},
  author = {Zhiquan Wu and Kaining Ying and Guanglu Wan and Jie Hu and Henghui Ding},
  year   = {2026},
  url    = {https://github.com/FudanCVL/RoboMurphy}
}
```

代码采用 [Apache 2.0](LICENSE) 许可。[第三方资产](docs/ASSETS.md)需单独获取，遵循各自的许可证。
