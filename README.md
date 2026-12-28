<h1 align="center">RoboAReaL</h1>

<p align="center">
  <strong>Distributed reinforcement learning for Robot-Use Agents</strong><br>
  <a href="README.zh-CN.md">中文</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#how-it-works">How it works</a> · <a href="#quickstart">Quickstart</a> · <a href="#train-an-agent">Training</a> · <a href="#integrations">Integrations</a> · <a href="https://github.com/areal-project/AReaL">AReaL</a>
</p>

**v0.1.0 Alpha · Research preview** · [Try the CPU demo](#quickstart) · [Documentation](docs/README.md) · [Installation and scope](docs/guides/alpha.md) · [Changelog](CHANGELOG.md) · [Apache-2.0](LICENSE)

<img align="right" src="docs/assets/roboareal.svg" alt="Robot arm picking up a block" width="140">

**Train the model behind your robot agent while keeping its planning loop and tools.** RoboAReaL connects an LLM or VLM to physics simulators, records which model responses led to each outcome, and sends those trajectories to [AReaL](https://github.com/areal-project/AReaL) for asynchronous training.

A robot has already grasped a bowl. Should it lift, adjust its grip, or look again? With a checkpointable agent and simulator, save that decision once, try several continuations from the same grasp, and train on the responses each branch generated. Workers can prepare the next scene while the model is thinking.

<br clear="right">

## Benchmarks

| What changed | Measured result | Workload |
| --- | --- | --- |
| **Simulator replay** | **3.33× throughput** · 473.33 → 142.05 s | [732 LIBERO episode replays](docs/benchmarks/libero-replay.md) with fused Panda control |
| **Live rollout throughput** | **2.04×** · 5.46 → 11.16 episodes/s | [ManiSkill with Qwen3.5-9B](docs/benchmarks/runtime-systems.md), eight concurrent episodes, routing to one vs two inference replicas |
| **Training time** | **18.8% less time** · 101.7 → 82.5 s | [Eight ManiSkill LoRA updates](docs/benchmarks/runtime-systems.md#training-and-idle-time), compared with the faster of two baseline runs |
| **LoRA recovery checkpoint** | **10.36 GB → 5.63 MB** · median save time 28.05 → 7.68 s | [One H100, three saves per run](docs/benchmarks/native.md#checkpoints). Both runs resumed at the first update and finished all three. |
| **Held-out task success** | **32/68 → 42/68** and **41/68 → 42/68** | [Two independent Qwen3.5-4B runs](docs/benchmarks/libero-training.md), each with 36 LoRA updates on LIBERO bowl transfer |

These are separate experiments on shared H100 hardware. **The 3.33× result measures simulator replay** with agents and the optimizer offline. The default Integrated configuration reached **3.29×** on the same workload. The time for native AReaL training to reach a given success rate remains unmeasured.

<details>
<summary><strong>Where does the LIBERO speedup come from?</strong></summary>

Two logs contain 180 and 186 episodes from Uni-Robot-Agent and Qwen Code. We replayed each log twice per configuration, reversing the configuration order on the second pass. All 24 local trials across six configurations matched the reference decision images, final physics states and outcomes.

| Selected configuration | What it does | Time for 732 replays ↓ | Episodes/s ↑ | vs. reference |
| --- | --- | ---: | ---: | ---: |
| Reference | Stock Panda step and both camera views | 473.33 s | 1.55 | 1.00× |
| Combined | Native physics, deferred rendering and transition reuse | 174.68 s | 4.19 | 2.71× |
| Fused | Adds native actuation and compiled Panda feedback control | **142.05 s** | **5.15** | **3.33×** |
| Integrated | Adds reuse across camera views and bundles worker replies | 143.70 s | 5.09 | **3.29×** |

Rates divide total episodes by total elapsed time across both logs. Including worker startup and warmup reduces the Fused speedup to **3.08×**. Fused led on the first log and Integrated on the second. The two configurations finished only 1.65 seconds apart overall.

[Replay protocol and raw logs](docs/benchmarks/libero-replay.md#local-replay) · [Torque checks](docs/benchmarks/libero-replay.md#panda-feedback) · [Reproduce the comparison](docs/simulation/simulation-execution.md#build-and-compare)

</details>

<details>
<summary><strong>What changed during live rollouts and training?</strong></summary>

- **Rollouts.** Across 512 timed PushCube and PullCube episodes, actions and outcomes matched. The 2.04× ratio is sensitive to shared-host load. Both replicas stayed loaded. At concurrency eight, routing to both reduced mean trial p95 latency from 2.06 to 0.91 s. Raising concurrency to 16 reduced throughput to 10.37 episodes/s and raised p95 to 2.07 s. [Raw measurements](docs/evidence/maniskill/systems.json)
- **Worker recovery.** After we terminated a simulator, a replacement restored the decision and finished the same episode in **19.11 s** including startup and replay. Image hashes, tool choices and the outcome matched. [Failure test](docs/benchmarks/runtime-systems.md#qwen35-9b-and-maniskill-scaling)
- **Training.** With one policy server, the two baselines took 150.0 and 101.7 s. The optimized run combined scene lookahead, up to four active groups, binary transport, view reuse and processor caching. All three scored 4/8 on held-out states. Timing excludes service startup and final evaluation. [Training study](docs/benchmarks/runtime-systems.md#training-and-idle-time)
- **Learning.** Each LIBERO evaluation paired 34 held-out scenes with two agents. The task starts partway through a demonstration and tests whether the agent finishes the transfer. The two runs gained 10 and 1 successes respectively. The larger gain did not repeat. [Per-agent scores and uncertainty](docs/benchmarks/libero-training.md#training-and-held-out-cases)

</details>

## How it works

| Robot training problem | What RoboAReaL does |
| --- | --- |
| **State reuse** · Repeating a long approach | [Save the decision](docs/simulation/physical-state.md) with controller state, agent history, tools and randomness. Fork at validated tool boundaries and mask the shared prefix from the loss. |
| **Scheduling** · Waiting for physics, rendering and inference | [Keep workers warm](docs/simulation/simulator-workers.md), prepare upcoming scenes and render views when the agent needs them. [Schedule work](roboareal/execution.py) across groups so a slow tool call need not stall every episode. |
| **Policy consistency** · Updating weights mid-episode | [Pin one policy revision per group](roboareal/rollout/pinned.py), including retries. Train on generated response tokens, exclude tool feedback and reject stale groups. |
| **Recovery** · Losing work after an interruption | [Restore compatible simulator state](docs/simulation/simulator-workers.md), [resume training](docs/training/checkpoints.md) and [recover completed evaluation cases](docs/training/evaluation.md#recover-an-interrupted-panel). |

Agents without checkpoint hooks can start fresh episodes. Branching requires the agent, simulator and all stateful tools to restore the same decision.

In the native LIBERO path, **AReaL schedules workers and manages FSDP training and SGLang inference**. RoboAReaL adds the robot workflow, simulator reuse, episode-level credit assignment and checks linking trajectories to the weights that produced them. [Native distributed training](docs/training/native-areal-cluster.md)

## Quickstart

Try the CPU demo with CPython 3.11–3.13. It needs no GPU, model weights, API key or simulator. The installer creates a fresh `.venv-alpha`, checks the dependency hashes and runs the installed CLI outside the checkout.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python scripts/install_alpha.py
```

Look for `replay_matches: 3`. A scripted gripper shares the approach and grasp across three continuations. The branches use **8 actions instead of 12** and reproduce all three fresh outcomes. The rewards are `[1, 0, 0]`. This is a deterministic state and credit assignment example. It runs no model or optimizer.

Already have the source? Run `python -S -m roboareal.cli demo` offline. For [Docker, offline installation and GPU prerequisites](docs/guides/alpha.md), see the Alpha guide.

For development, run the following in a separate active environment from the repository root. The wheel contains the core framework. Training recipes, examples and benchmark records live in this checkout.

```bash
python -m pip install -e .
roboareal --help
python -S docs/evidence/replay/verify.py
python -S docs/evidence/native/verify.py
```

Both checks run offline with the Python standard library. The first prints replay throughput for each log (`recorded-60` and `recorded-62`). The second checks the held-out diagnostic cases, counts the episodes used in training and includes the failed launch when computing [throughput after recovery](docs/benchmarks/native.md#recovering-a-timed-out-publication).

<details>
<summary><strong>Try state reuse in Python with no simulator</strong></summary>

Save two agent histories over the same physical state. Pinning one branch keeps its parent alive when the other branch is collected.

```python
from tempfile import TemporaryDirectory
from roboareal.states import StateStore

with TemporaryDirectory() as root:
    states = StateStore(root, dedup=True)
    scene = dict(contract="demo-v1", physical={"qpos": [0.2]}, tools={}, rng={})
    start = states.save(**scene, node="ready", context=[])
    left = states.save(**scene, node="plan", context=["left"], parent=start)
    right = states.save(**scene, node="plan", context=["right"], parent=start)
    with states.pin(left):
        states.collect(retain=[])
        assert states.load(left)["parent"] == start
        assert not states.path(right).exists()
```

</details>

## Run a simulation

For [LIBERO](docs/simulation/simulation-execution.md), build the native extension and compare it with the stock controller on the same assets. For a CPU-only ManiSkill example on Linux, set `MANISKILL_PYTHON` to an environment with ManiSkill, SAPIEN, PyTorch, Pillow and task assets.

```bash
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
python -m recipes.rua.benchmark --cpu-workers 2 \
  --maniskill-python "$MANISKILL_PYTHON" --warmup --seeds 2 --branches 4 \
  --output runs/cpu-demo
python -m recipes.rua.report runs/cpu-demo
```

This uses a scripted policy and checks restored outcomes against replay. Use a fresh output directory per run. Inspect `summary.json` for timings and `certification.json` for outcome checks. See [visual rollouts and migration tests](docs/benchmarks/runtime-systems.md#reproduce) for the GPU experiment.

## Train an agent

### Bring your own agent

Keep your existing command, prompts, tools and stopping rules. Supply the command, tasks and a reward function through [Python or YAML](docs/guides/quickstart.md#use-an-existing-command). Each episode gets a private working directory and a session-scoped, OpenAI-compatible model endpoint.

- **First training job** · Follow the [four-update ManiSkill example](docs/guides/quickstart.md#run-a-real-training-job) with Qwen Code and Uni-Robot-Agent. The local `roboareal train` path supports [LoRA and full-parameter training](docs/training/parameterization-and-weight-sync.md) with vLLM.
- **Distributed LIBERO study** · Use the native `roboareal cluster` path with Qwen3.5-4B, FSDP LoRA and SGLang. The paired study below also uses vLLM for evaluation.

### Compare Reference and Integrated on one host

Follow the [environment and agent setup](docs/training/native-areal-cluster.md#一条命令完成配对实验) first. Pass the IDs of your assigned GPUs from `nvidia-smi`. With [one GPU](configs/cluster/libero-1gpu.yaml), AReaL alternates between FSDP training and SGLang rollouts on the same device. With [two](configs/cluster/libero-2gpu.yaml), [four](configs/cluster/libero-4gpu.yaml) or [six](configs/cluster/libero-6gpu.yaml), the two roles have dedicated GPUs. Six GPUs give you two training ranks and four rollout replicas.

For a single device, replace `--gpus 0 1 2 3 4 5` with its ID, such as `--gpus 1`, in both commands. Use a fresh directory for each placement. Add `--eval-python /path/to/vllm/bin/python` if evaluation uses a separate interpreter.

```bash
# Preview only. Checks dependencies, GPU availability and the experiment settings.
python -m recipes.libero.native_study runs/pair-812 --gpus 0 1 2 3 4 5

# Start or resume on the same assigned GPUs.
python -m recipes.libero.native_study runs/pair-812 --gpus 0 1 2 3 4 5 --run

# Read published updates and validated case counts from another terminal.
python -m recipes.libero.native_study runs/pair-812 --status

# Verify results offline.
python -m recipes.libero.native_study runs/pair-812 --report
```

The study checks for busy devices before launch. Its three-update smoke test checks that training actually used rollouts from an updated policy. After a short evaluation, each configuration trains for **32 updates** with 24 episodes per update. Both runs evaluate the same **68 cases** at steps **0, 12, 24 and 32**. The [reports](docs/training/native-areal-cluster.md#采样和训练报告) cover updates per hour, GPU-hours per update, policy lag and time to a shared success target.

**One H100, two live agents.** At [24 training episodes per update](docs/benchmarks/native.md#eight-groups-per-update), native AReaL sampled 147 LIBERO episodes and trained on 72 with varied rewards in their groups. Qwen Code contributed 33 and Uni-Robot-Agent contributed 39. All three LoRA updates used the latest policy. The Integrated simulator reused 6,382 of 9,784 recorded control steps. A separate [serving test](tests/test_native_sglang_gpu.py) verified that releasing and restoring GPU memory preserved output probabilities.

**When publication fails.** In a [longer Reference run](docs/benchmarks/native.md#recovering-a-timed-out-publication), a timeout left two adapters labeled 17. AReaL restored revision 16, retrained the next batch and published the replacement. The report counts the failed attempt's time and excludes its uncommitted gradients. All 136 groups in the first 17 retained updates used the current policy.

The [native study guide](docs/training/native-areal-cluster.md#同一训练预算能拿到什么策略) shows how to compare the latest evaluated checkpoint available to each arm under the same training GPU-hour cap.

The six-GPU profile has passed software preflight. CPU tests cover [two-rank updates](tests/test_native_update.py). Multi-GPU training efficiency and the [128-GPU placement plan](docs/training/native-areal-cluster.md#部署与运行) still need hardware measurements.

## Integrations

| I want to… | Start here |
| --- | --- |
| Connect an existing agent | [Minimal agent](examples/blackbox_agent/minimal_agent.py) · [Qwen Code and Uni-Robot-Agent](examples/blackbox_agent/README.md) · [REST and MCP](docs/guides/integration-guide.md) |
| Add a simulator or a learned tool | [Environment protocols](roboareal/interfaces.py) · [State transfer](docs/simulation/physical-state.md) · [OpenPI π0.5 worker](recipes/rua/pi05.py) |
| Implement a rollout backend | [Developer guide](docs/guides/developer-guide.md) · [AReaL workflow](roboareal/backends/areal.py) · [Decision groups](recipes/rua/learning.py) |
| Inspect or recover a job | [Profiling](docs/training/profiling.md) · [Checkpoints](docs/training/checkpoints.md) · [Worker recovery](docs/simulation/simulator-recovery.md) · [Evaluation](docs/training/evaluation.md) |

## Documentation

[All guides](docs/README.md) · [Local training setup](docs/guides/standalone.md) · [Simulation performance](docs/simulation/simulation-execution.md) · [Verify the benchmarks](docs/README.md#benchmarks)
