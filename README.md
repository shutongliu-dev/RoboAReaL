# RoboAReaL

**Distributed RL infrastructure for post-training the LLMs and VLMs behind Robot-Use Agents (RUA).**

RoboAReaL schedules agent rollouts across simulators, model servers and tool workers. A rollout can resume from a physical decision state, reuse observations, and sample several continuations under one policy revision. The reference training stack feeds the resulting tokens and tool receipts into [AReaL](https://github.com/areal-project/AReaL).

[Runtime measurements and reproduction](docs/runtime-systems.md) · [Training dependencies](docs/standalone.md)

[Quickstart](#quickstart) · [Run a simulation](#run-a-simulation) · [Train an agent](#train-an-agent) · [Benchmarks](#benchmarks) · [Integrations](#integrations)

## Why physical state matters

Suppose a robot has just grasped a cup. The agent can reposition it, invoke a learned placement policy, or ask for another observation. Repeating the approach and grasp for every candidate consumes simulator time and can leave the cup in a different pose each time.

RoboAReaL can restore the same decision state for each candidate. The branches share the physical prefix, sample actions independently under one behavior policy, and receive separate execution feedback. The trainer assigns credit to the model outputs generated **after the fork**.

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

## Three runtime capabilities

| Capability | How it works | Implementation |
| --- | --- | --- |
| Physical state virtualization | Keep simulators alive, prepare scenes ahead of admission, and save physical state, random generators, agent context and tool state at supported decision boundaries. Move a checkpoint to another worker and verify its restoration. | [Scene pool](roboareal/backends/scene_pool.py) · [State store](roboareal/states.py) · [Replay checks](roboareal/conformance.py) |
| Physical-aware execution scheduling | Add execution nodes as the agent chooses tools. Interleave inference, planning, simulation and rendering across branches. Schedule ready work using resource availability, waiting time, recent latency and worker locality. | [Execution DAG and worker fleet](roboareal/execution.py) · [Runtime example](recipes/rua/runtime.py) |
| Elastic distributed rollout runtime | Scale a pool of local or SSH workers with demand. Drain leases before replacement, recover isolated simulators and route model calls to replicas with the required policy revision. | [Fleet](roboareal/elastic.py) · [Transport](roboareal/backends/worker.py) · [Replica router](roboareal/inference/router.py) |

Each simulator adapter owns its state codec and action semantics. The core provides scheduling, state and worker contracts. The training recipe uses fixed sampling by default. [Sampling strategies](roboareal/sampling.py) can supply task weights and group budgets independently, including the existing [learning-aware allocator](roboareal/allocation.py).

## Quickstart

Use Python 3.11 or newer. The core package has no third-party runtime dependencies. Run these commands from a source checkout to include the tests and recipes.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests that require optional training libraries skip when those libraries are absent.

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

The [standalone launcher](recipes/rua/train.sh) connects the [ManiSkill rollout factory](recipes/rua/learning.py) to the [group queue](roboareal/rollout/groups.py), [native trainer](roboareal/trainer/async_train.py) and [vLLM recorder](roboareal/inference/recorder.py). No previous run or external robotics project is required. Provision the [training dependencies and model](docs/standalone.md) first.

```bash
export MODEL=/models/Qwen3.5-9B
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
export TRAIN_GPU=0 POLICY_GPU=1 OUT=runs/push-pull
VARIANT=runtime bash recipes/rua/train.sh --steps 8 --max-lag 2
```

The trainer creates a zero-delta LoRA adapter from the local model's tensor shapes. To continue an interrupted run, repeat the command with `--resume`. To seed a new experiment from a native checkpoint, pass `--initial /path/to/checkpoint`. For a different harness, supply an importable factory to `python -m roboareal.trainer` under torchrun.

**Live GPU validation.** Qwen3.5-9B completed 18 native updates on the independent contact recipe. Greedy task success on fresh seeds increased from 0/32 to 16/32. All 16 successes started at table height. The harder hovering state remains unsolved on that checkpoint. A separate Uni-Robot-Agent session run exercised two vLLM replicas, MCP and OpenPI. See the [training and profiling study](docs/rua-gpu.md) for commands, negative results and limits.

## Benchmarks

[Distributed systems study](docs/runtime-systems.md) covers 512 measured ManiSkill episodes with one or two Qwen3.5-9B inference replicas, forced simulator failure, cross-host MuJoCo continuations and eight-update training runs. The two-replica sweep peaked at 8 concurrent rollouts. Increasing concurrency to 16 raised tail latency and reduced throughput on the shared test host.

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

Research prototype. Snapshot support is limited to compatible controllers at completed tool boundaries. Checkpoint transfer has been tested across GPUs on one simulator host with a remote controller. MuJoCo CPU state migration has also been exercised between Windows and Linux. Multi-host GPU training remains unverified. The reference trainer uses a single training rank.
