<h1 align="center"><em>RoboAReaL</em> · Distributed RL Infrastructure<br>for Robot-Use Agents</h1>

<p align="center">
  | <a href="#quickstart"><strong>Quickstart</strong></a>
  | <a href="docs/quickstart.md">Training guide</a>
  | <a href="docs/rua.md"><strong>中文文档</strong></a>
  | <a href="#benchmarks">Benchmarks</a>
  | <a href="#integrations">Integrations</a>
  | <a href="https://github.com/areal-project/AReaL">AReaL</a> |
  <br>
  <a href="docs/standalone.md"><img src="docs/assets/stack.svg" width="322" alt="Python 3.11+, AReaL 2.1.1, vLLM 0.20.2"></a>
</p>

<img align="right" src="docs/assets/roboareal.svg" alt="RoboAReaL robot arm picking up a block" width="20%">

**RoboAReaL** is an asynchronous reinforcement learning system for post-training the **LLMs and VLMs behind Robot-Use Agents (RUA)**. It coordinates model inference, tool calls and physics simulation across persistent workers.

Suppose a robot has just picked up a cup. Should it place the cup, adjust its grip or take another look? RoboAReaL lets the agent **try each option from the same grasp**, without replaying the approach every time.

While one group explores those choices, workers can prepare the next scene and [AReaL](https://github.com/areal-project/AReaL) can train on completed rollouts. Both the local `train` driver and the LIBERO cluster workflow pin the policy version for each group.

On one host, LIBERO presets for [two](configs/cluster/libero-2gpu.yaml), [four](configs/cluster/libero-4gpu.yaml) and [six](configs/cluster/libero-6gpu.yaml) GPUs run the same experiment through the native AReaL local scheduler. The [controller guide and reuse audit](docs/native-areal-cluster.md) covers the [resumable one-command paired study](docs/native-areal-cluster.md#一条命令完成配对实验) and [multi-node deployment](configs/cluster/libero.yaml) with Ray or Slurm. The 128-GPU example is a placement plan. Throughput and learning quality of the native path are unmeasured at every size.

> Save a decision point once. Explore several continuations. Train on the actions each branch actually sampled.

**RoboAReaL Highlights**

- 🧊 **[Physical State Virtualization](roboareal/states.py)** saves the simulator, agent context and tool state together. Fork a branch, reuse a camera view or resume on another worker.
- ⚡ **[Physical-aware Execution Scheduling](roboareal/execution.py)** overlaps model calls, planning, rendering and physics across rollout groups as resources become available.
- 🌐 **[Elastic Distributed Rollout Runtime](roboareal/elastic.py)** scales the worker pool with demand, recovers failed simulators and routes requests to replicas serving the right policy version.

## 📰 News

- [Inspect an interrupted evaluation](docs/evaluation.md#recover-an-interrupted-panel) with `roboareal panel-status`. Recover verified scores without resampling. [Inspect native rollout workers](docs/native-areal-cluster.md#采样和训练报告) with `roboareal cluster-report` to find rejected groups, policy lag, training bottlenecks and GPU cost per update. Compare two finished trials with `roboareal cluster-compare`.
- **2026-12-15** · [Train an existing agent](docs/quickstart.md) with a command, tasks and a scoring function from Python or YAML. The framework launches the same external rollout backend and AReaL trainer for both.
- **2026-12-15** · [Two external agents on LIBERO](docs/evidence/2026-12-15/libero.md) finished two 36-update continuation runs at 42/68 each, from baselines of 32/68 and 41/68. [100 updates on ManiSkill](docs/evidence/2026-12-15/external.md) include per-case regressions and policy lag.

- **2026-12-15** · [External agent training](docs/external-training.md) — Qwen Code and Uni-Robot-Agent collected visual ManiSkill trajectories for two successive LoRA updates. Both used the final policy in a fresh episode.
- **2026-12-15**
- **2026-12-15** · [Full-parameter RL and weight sync](docs/parameterization-and-weight-sync.md) — Qwen3.5-9B full-weight FSDP training on 4 H100s with in-memory XCCL publication, versioned routing, checkpoint reload and a LoRA regression run.
- **2026-12-14** · [Distributed training](docs/pipeline-scaling.md) — Live ManiSkill rollouts with two and four FSDP training GPUs, matched replay timings and a replica routing test.
- **2026-12-14** · [Runtime study](docs/runtime-systems.md) — 512 timed ManiSkill episodes, a simulator failure test and cross-host MuJoCo state migration.
- **2026-12-14** · [Standalone training](docs/rua-gpu.md) — Qwen3.5-9B training on ManiSkill and a separate Uni-Robot-Agent run with MCP tools and OpenPI.

## Quickstart

Use Python 3.11 or newer. The core package has no third-party runtime dependencies. Run these commands from a source checkout to include the tests and recipes.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests that require optional training libraries skip when those libraries are absent.

**Have an agent already?** [Use the Python client or YAML configuration](docs/quickstart.md#use-an-existing-command). The command keeps its own planning and tool loop. Each episode receives a session-scoped model endpoint and a private working directory. To try a real training run, follow the [four-update ManiSkill recipe](docs/quickstart.md#run-a-real-training-job).

### Try state reuse on CPU

This example creates two agent contexts over the same physical state, then releases one branch. The surviving child keeps its ancestor alive. A simulator provides the physical payload in a real deployment.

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

## Run a simulation



The ManiSkill benchmark compares full prefix replay, serial state restoration, concurrent FIFO execution and adaptive scheduling with matched action sequences. It runs without an LLM checkpoint or a trainer.

On Linux, set `MANISKILL_PYTHON` to an environment containing ManiSkill, SAPIEN, PyTorch, Pillow and the task assets. For a state-only run, use two CPU processes. The scripted policy reads tool history and end-effector state. This mode skips rendering, CUDA state and model inference.

```bash
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
python -m recipes.rua.benchmark --cpu-workers 2 \
  --maniskill-python "$MANISKILL_PYTHON" --warmup --seeds 2 --branches 4 \
  --output runs/cpu-demo
python -m recipes.rua.report runs/cpu-demo
```

For RGB observations, use a Vulkan renderer and two NVIDIA GPUs. Here `--physics cpu` selects the physics engine only.

```bash
python -m recipes.rua.benchmark \
  --maniskill-python "$MANISKILL_PYTHON" --render-gpus 0 1 \
  --physics cpu --warmup --seeds 2 --branches 4 --output runs/fork-demo
python -m recipes.rua.report runs/fork-demo
```

Use a fresh output directory for each run. Repeat with `--reverse` to check sensitivity to run order. Inspect `summary.json` for timings, `events.jsonl` for node dependencies and service times, and `certification.json` for states that changed task outcomes. The benchmark exits with an error if a state fails the outcome or migration checks.

## Train an agent

The [standalone launcher](recipes/rua/train.sh) connects the [ManiSkill rollout factory](recipes/rua/learning.py) to the [group queue](roboareal/rollout/groups.py), [native trainer](roboareal/trainer/async_train.py) and [vLLM recorder](roboareal/inference/recorder.py). No previous run or external robotics project is required. Provision the [training dependencies and model](docs/standalone.md) first. The [runtime configuration](configs/rua-runtime.json) uses MessagePack, so install `msgpack` in both the controller and simulator environments.

```bash
export MODEL=/models/Qwen3.5-9B
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
export TRAIN_GPU=0 POLICY_GPU=1 OUT=runs/push-pull
VARIANT=runtime bash recipes/rua/train.sh --steps 8 --max-lag 2
```

The default Qwen3.5 recipe creates a zero-delta LoRA adapter. For a new job, select the trainable weights in the configuration's `parameterization` field. Both LoRA and full-parameter training use `roboareal train --config ...`. See the [single-rank](configs/contact-full.json) and [two-rank](configs/contact-full-dp.json) full examples. Both require a separate vLLM GPU. Full training currently publishes to one serving instance.

Use `--resume` with the original configuration after an interruption. The journal restores committed weights, optimizer, scheduler and rank RNG state. Preview old versions with `roboareal prune RUN --keep-last 3`. See [checkpoint retention](docs/checkpoints.md), [training and publication](docs/parameterization-and-weight-sync.md) and [paired evaluation](docs/evaluation.md).

**Live GPU validation.** Qwen3.5-9B completed 18 native updates on the independent contact recipe. Greedy task success on fresh seeds increased from 0/32 to 16/32. All 16 successes started at table height. The harder hovering state remains unsolved on that checkpoint. A separate Uni-Robot-Agent session run exercised two vLLM replicas, MCP and OpenPI. See the [training and profiling study](docs/rua-gpu.md) for commands, negative results and limits.

## Bring your own agent



## How it works

The [runtime](recipes/rua/runtime.py) restores a decision point and sends each continuation through the agent harness. The trainer masks the shared prefix and learns from the model tokens generated **after the fork**.

```mermaid
flowchart LR
    S["Decision state"] --> B["Sample branches"]
    B --> A["Agent harness"]
    A --> D{"Tool choice"}
    D --> P["Learned policy"]
    D --> C["Program or planner"]
    P --> E["Simulator worker"]
    C --> E
    E -->|Observation and receipt| A
    E -->|Checkpoint| S
    A -->|Completed trajectories| G["Group rewards and token masks"]
    G --> T["AReaL trainer"]
    T -->|Publish policy revision| B
    G -.->|Optional sampling strategy| B
```

Each simulator adapter owns its state codec and action semantics. The core provides scheduling, state and worker contracts. The training recipe uses fixed sampling by default. [Sampling strategies](roboareal/sampling.py) can supply task weights and group budgets independently, including the existing [learning-aware allocator](roboareal/allocation.py).

## Benchmarks

The [experiment log](docs/evidence/2026-12-15/README.md) separates [one vs two OpenPI replicas](docs/evidence/2026-12-15/service-scaling.md), [external agent learning curves](docs/evidence/2026-12-15/libero.md) and [restart tests](docs/evidence/2026-12-15/full-training.md). Use `roboareal report RUN --output PROFILE` to [inspect a run](docs/profiling.md) without a running server.

We ran **512 timed episodes** of PushCube and PullCube with Qwen3.5-9B, 16 warm ManiSkill workers and GPU rendering on a shared H100 server. Each episode involved two visual decisions. Actions and outcomes matched across configurations.

| Concurrent rollouts | One replica (episodes/s) | Two replicas (episodes/s) | Two replicas, mean trial p95 |
| ---: | ---: | ---: | ---: |
| 1 | 0.99 | 1.50 | 1.10 s |
| 4 | 3.77 | 4.60 | 1.35 s |
| 8 | 5.46 | **11.16** | **0.91 s** |
| 16 | **9.30** | 10.37 | 2.07 s |

With two replicas, increasing concurrency from 8 to 16 more than doubled tail latency and reduced throughput. Both models stayed resident during the sweep. The one-replica trials sent requests to the first server only.

**Training.** With one inference server, the runtime configuration completed eight updates in **82.5 s**. The two baseline runs took 101.7 s and 150.0 s. All three scored 4/8 on the held-out states. These short runs measure runtime performance under shared load. They leave time to target accuracy open.

[Full study and reproduction](docs/runtime-systems.md) · [Raw measurements](docs/evidence/runtime-20261214/systems.json) · [Migration tests](docs/evidence/runtime-20261214/migration.json)

## Integrations

| To add or use | Start here |
| --- | --- |
| An agent harness | Implement `EpisodeHarness.run_episode(job)` in your adapter. [HarnessWorkflow](roboareal/backends/areal.py) submits jobs through AReaL's workflow executor. |
| A simulator | Implement the [environment protocols](roboareal/interfaces.py). Add a codec for supported decision boundaries and compare restored continuations against replay before enabling forks. |
| A training backend | Pass `--environment package.module:factory` to the [trainer CLI](roboareal/trainer/__main__.py). The factory accepts `(args, settings, traces)` and returns a `RolloutGroupBackend`. See [DecisionGroups](recipes/rua/learning.py) for the behavior-policy binding and trace format. |
| A learned tool | See the [OpenPI π0.5 worker](recipes/rua/pi05.py) for an example of a separate inference service operating alongside bounded Cartesian programs. |

The reference training pipeline uses AReaL v2.1.1, vLLM and LoRA. It pins a policy revision for each group, masks prompts and tool feedback, rejects stale groups, and journals checkpoints before publishing new weights. The wheel includes `roboareal`. Simulator recipes run from a source checkout.

## Documentation

- [Runtime scaling, fault injection and profiling](docs/runtime-systems.md)






## Project status

Research prototype. Snapshot support is limited to compatible controllers at completed tool boundaries. Checkpoint transfer has been tested across GPUs on one simulator host with a remote controller. MuJoCo CPU state migration has also been exercised between Windows and Linux. The default trainer uses one training rank. The [experimental FSDP driver](docs/pipeline-scaling.md) supports multiple training GPUs on one host. Multi-host GPU training remains unverified.
