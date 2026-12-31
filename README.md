<h1 align="center">RoboAReaL</h1>

<p align="center">
  <strong>Distributed reinforcement learning for robot agents</strong><br>
  <a href="README.zh-CN.md">中文</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#how-it-works">How it works</a> · <a href="#quickstart">Quickstart</a> · <a href="#train-an-agent">Training</a> · <a href="#integrations">Integrations</a>
</p>

**v0.1.0 Alpha · Research preview** · [Documentation](docs/quickstart.md) · [Tags](https://github.com/shutongliu-dev/RoboAReaL/tags) · [Apache-2.0](LICENSE)

<img align="right" src=".github/assets/roboareal.svg" alt="Robot arm picking up a block" width="140">

**Train the model behind your robot agent while keeping its planning loop and tools.** RoboAReaL connects an LLM or VLM to physics simulators, records which model responses led to each outcome, and sends those trajectories to [AReaL](https://github.com/areal-project/AReaL) for asynchronous training.

A robot has already grasped a bowl. Should it lift, adjust its grip, or look again? With a checkpointable agent and simulator, save that decision once, try several continuations from the same grasp, and train on the responses each branch generated. Workers can prepare the next scene while the model is thinking.

<br clear="right">

## Benchmarks

| What changed | Measured result | Workload |
| --- | --- | --- |
| **Simulator replay** | **3.33× throughput** · 473.33 → 142.05 s | [732 LIBERO episode replays](docs/benchmarks.md#libero-replay) with fused Panda control |
| **Live rollout throughput** | **2.04×** · 5.46 → 11.16 episodes/s | [ManiSkill with Qwen3.5-9B](docs/benchmarks.md#maniskill), eight concurrent episodes, routing to one vs two inference replicas |
| **Training time** | **18.8% less time** · 101.7 → 82.5 s | [Eight ManiSkill LoRA updates](docs/benchmarks.md#maniskill), compared with the faster of two baseline runs |
| **LoRA recovery checkpoint** | **10.36 GB → 5.63 MB** · median save time 28.05 → 7.68 s | [One H100, three saves per run](docs/benchmarks.md#native-areal). Both runs resumed at the first update and finished all three. |
| **Held-out task success** | **32/68 → 42/68** and **41/68 → 42/68** | [Two independent Qwen3.5-4B runs](docs/benchmarks.md#held-out-success), each with 36 LoRA updates on LIBERO bowl transfer |

These are separate experiments on shared H100 hardware. **The 3.33× result measures simulator replay** with agents and the optimizer offline. The default Integrated configuration reached **3.29×** on the same workload. The time for native AReaL training to reach a given success rate remains unmeasured.

The ManiSkill timing covers eight optimizer updates, excluding startup and final evaluation. The two LIBERO training seeds finished with the same score but improved by 10 and 1 cases respectively. [Methods and results](docs/benchmarks.md).

## How it works

| Robot training problem | What RoboAReaL does |
| --- | --- |
| **State reuse** · Repeating a long approach | [Save the decision](docs/simulation.md#try-branching-in-python) with controller state, agent history, tools and randomness. Fork at validated tool boundaries and mask the shared prefix from the loss. |
| **Scheduling** · Waiting for physics, rendering and inference | [Keep workers warm](docs/simulation.md#workers), prepare upcoming scenes and render views when the agent needs them. [Schedule work](roboareal/execution.py) across groups so a slow tool call need not stall every episode. |
| **Policy consistency** · Updating weights mid-episode | [Pin one policy revision per group](roboareal/rollout/pinned.py), including retries. Train on generated response tokens, exclude tool feedback and reject stale groups. |
| **Recovery** · Losing work after an interruption | [Restore compatible simulator state](docs/simulation.md#recovery), [resume training](docs/training.md#resume-a-run) and [recover completed evaluation cases](docs/training.md#evaluation). |

Agents without checkpoint hooks can start fresh episodes. Branching requires the agent, simulator and all stateful tools to restore the same decision.

In the native LIBERO path, **AReaL schedules workers and manages FSDP training and SGLang inference**. RoboAReaL adds the robot workflow, simulator reuse, episode-level credit assignment and checks linking trajectories to the weights that produced them. [Native distributed training](docs/training.md#native-areal)

## Quickstart

Run the scripted CPU example with Python 3.11–3.13. It uses only the standard library.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m roboareal demo
```

Look for `"replay_matches": 3`. Sharing the approach and grasp takes **8 actions** across three branches, compared with **12** for independent replays. The rewards are `[1, 0, 0]`. [Try it in Python](docs/simulation.md#try-branching-in-python) or [install the CLI](docs/quickstart.md).

Preview a four-update training job in Bash. The paths and GPU IDs below are placeholders. This command checks the job configuration without loading weights, allocating GPUs or writing output.

```bash
MODEL=. OUT=runs/preview TRAIN_GPU=0 POLICY_GPU=1 MANISKILL_PYTHON=python \
  python -m roboareal train --config configs/external-cube.json --dry-run
```

## Train an agent

- **Existing agent** · Supply the command, tasks and reward function through [Python or YAML](docs/integration.md). The agent keeps its tools and receives an OpenAI-compatible endpoint for each episode.
- **Local training** · Follow the [ManiSkill example](docs/training.md#local-training) for vLLM, LoRA and a held-out evaluation.
- **Distributed training** · Set up the [native LIBERO environment](docs/training.md#native-areal) on Linux. Even the placement preview requires AReaL. The commands below preview, launch and inspect a Reference vs Integrated run on two assigned GPUs.

```bash
export EVAL_PYTHON=/path/to/vllm/bin/python
python -m recipes.libero.native_study runs/pair --gpus 0 1 --eval-python "$EVAL_PYTHON"
python -m recipes.libero.native_study runs/pair --gpus 0 1 --eval-python "$EVAL_PYTHON" --run
python -m recipes.libero.native_study runs/pair --status
```

Choose a [single GPU](configs/cluster/libero-1gpu.yaml) or [two](configs/cluster/libero-2gpu.yaml), [four](configs/cluster/libero-4gpu.yaml) or [six](configs/cluster/libero-6gpu.yaml) GPUs. Both arms evaluate 68 cases at steps 0, 12, 24 and 32. [Single-H100 results](docs/benchmarks.md#native-areal) cover sampling and restart behavior. Multi-GPU scaling remains unmeasured.

## Integrations

| Task | Start here |
| --- | --- |
| Connect tools | [REST and MCP](docs/integration.md#rest-and-mcp) · [Scripted agent, Qwen Code and Uni-Robot-Agent](examples/blackbox_agent/README.md) |
| Run a simulation | [ManiSkill on CPU](docs/simulation.md#maniskill) · [LIBERO replay](docs/simulation.md#libero-replay) · [Isaac Lab / RoboTwin](docs/simulation.md#isaac-lab-and-robotwin) |
| Inspect training | [Timeline](docs/training.md#profiling) · [Evaluation](docs/training.md#evaluation) · [Checkpoints](docs/training.md#checkpoints) |
| Extend RoboAReaL | [Developer guide](docs/development.md) · [Contributing](.github/CONTRIBUTING.md) · [Security](.github/SECURITY.md) |
