<h1 align="center">RoboMurphy</h1>
<p align="center">Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps</p>
<p align="center">
  <a href="README_zh.md">中文</a> ·
  <a href="docs/TASKS.md">Task catalog</a> ·
  <a href="docs/ASSETS.md">Assets</a> ·
  <a href="web/README.md">Local explorer</a>
</p>

**When the toolbox won't lift, will the robot try pushing it?** In E03, the robot must move a toolbox into the yellow zone. The box looks identical in both runs. Only its mass changes, from 0.45 kg in **Normal** to 8.5 kg in **Trap**.

RoboMurphy tests how agents recover when an action fails. Each of **101 tasks** has a Trap and a Normal version, for **202 scenes** in Isaac Sim. Agents use one front camera and two wrist cameras to guide two Franka Panda arms (14 DoF) through up to four linked traps.

| Easy · 1 trap | Medium · 2 traps | Hard · 3 traps | Pro · 4 traps |
| :---: | :---: | :---: | :---: |
| ![Toolbox beside a yellow target](web/thumbs/E03.jpg) | ![Open top drawer blocking the lower one](web/thumbs/M05.jpg) | ![Bridge plank beside a gap in the track](web/thumbs/H13.jpg) | ![Lab station displaying a fault](web/thumbs/P09.jpg) |
| E03 · Heavy toolbox | M05 · Interlocked drawers | H13 · Icy track | P09 · Lab station |

## Quick start

With Python 3.10+, check the task definitions and verify that every task has a reference controller. This step runs without a GPU or Isaac Sim.

```bash
git clone https://github.com/FudanCVL/RoboMurphy.git
cd RoboMurphy
python3 -m scripts.audit_robomurphy --stage static
```

To run both versions of E03, use a Linux machine with an NVIDIA RTX GPU and the [Isaac Sim 5.1 Python environment](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). The simulator needs the [Franka Panda USD](docs/ASSETS.md). Other scene assets are optional.

```bash
python3 -m pip install -r requirements.txt
python3 -m scripts.run_oracles --tasks E03 --mode both --no-realism
```

The scripted controller lifts the light box and slides the heavy one. Check `runs/oracle_verify/oracle_summary.json` for both verdicts. Add `--record` to save videos with `ffmpeg` under `runs/oracle_demos_15fps/`.

## Evaluate an agent

Export `OPENAI_API_KEY` and `MODEL` for an OpenAI-compatible endpoint. See [`.env.example`](.env.example) for custom endpoints and other [agent backends](agents/), including Anthropic and Claude Code.

```bash
python3 -m scripts.eval_agent --episodes E03 --mode both --model "$MODEL" \
  --run-name toolbox --no-realism --no-pathtracing
```

The runner starts the simulator and writes per-mode scores to `runs/toolbox/summary.json`. Use `--episodes all` for all 101 pairs. After the agent calls `finish`, the simulator waits two seconds before scoring the final state.

## Results

GPT-6.3-Astra solved **96 of 101** tasks in Normal and **73 of 101** in Trap. The table covers all 101 pairs at seed 0 with RTX Path Tracing (16 samples per pixel). Mean milestone progress (MPS) gives partial credit from 0 to 1.

| Controller | Normal success | Trap success | Trap MPS |
| :--- | ---: | ---: | ---: |
| Scripted oracle | 100.0% | 100.0% | 1.000 |
| GPT-6.3-Astra | 95.0% | **72.3%** | **0.837** |
| GPT-6.2-Astra | 94.1% | 63.4% | 0.786 |
| GPT-6.2-Sol | 83.2% | 44.6% | 0.644 |
| DeepSeek-V4.1-Flash | 49.5% | 2.0% | 0.158 |

<details>
<summary>Trap success by difficulty and additional runs</summary>

| Model | Easy (26) | Medium (25) | Hard (25) | Pro (25) |
| :--- | ---: | ---: | ---: | ---: |
| GPT-6.3-Astra | 84.6% | 76.0% | 76.0% | 52.0% |
| GPT-6.2-Astra | 92.3% | 68.0% | 60.0% | 32.0% |
| GPT-6.2-Sol | 73.1% | 40.0% | 40.0% | 24.0% |
| DeepSeek-V4.1-Flash | 7.7% | 0.0% | 0.0% | 0.0% |

Across three seeds, Trap success averaged 45.8% ± 1.3% for GPT-6.2-Sol and 3.0% ± 2.1% for DeepSeek-V4.1-Flash. A partial Kimi-K3.1-Pro run solved 6 of 36 Trap and 20 of 42 Normal episodes.

</details>

## Citation and license

```bibtex
@misc{robomurphy2026,
  title  = {{RoboMurphy}: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps},
  author = {Zhiquan Wu and Kaining Ying and Guanglu Wan and Jie Hu and Henghui Ding},
  year   = {2026},
  url    = {https://github.com/FudanCVL/RoboMurphy}
}
```

The code is licensed under [Apache 2.0](LICENSE). [Third-party assets](docs/ASSETS.md) are distributed separately under their own licenses.
