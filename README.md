# RoboAReaL

**Reinforcement learning infrastructure for post-training Robot-Use Agents (RUA).**

RoboAReaL trains language and vision-language models that control robots through tools. It lets a rollout worker save a simulator at a decision point, try several continuations, and send the model's sampled tokens and rewards to [AReaL](https://github.com/areal-project/AReaL).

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
    G -->|Cost and reward statistics| B
```

## Three runtime capabilities

| Capability | How it works | Implementation |
| --- | --- | --- |
| Physical state virtualization | Keep simulators alive, prepare scenes ahead of admission, and save physical state, random generators, agent context and tool state at supported decision boundaries. Move a checkpoint to another worker and verify its restoration. | [Scene pool](roboareal/backends/scene_pool.py) · [State store](roboareal/states.py) · [Replay checks](roboareal/conformance.py) |
| Physical-aware rollout scheduling | Add execution nodes as the agent chooses tools. Interleave inference, planning, simulation and rendering across branches. Schedule ready work using resource availability, waiting time, recent latency and worker locality. | [Execution DAG and worker fleet](roboareal/execution.py) · [Runtime example](recipes/rua/runtime.py) |
| Learning-aware resource allocation | Estimate how often a decision yields different rewards and how much it costs. Prioritize promising states, reserve budget for coverage, and decide whether to collect another pair. Log selection probabilities for advantage correction. | [Allocator](roboareal/allocation.py) · [Branch discovery](recipes/rua/branches.py) · [Training recipe](recipes/rua/learning.py) |

The core defines the contracts and scheduling logic. Each simulator adapter owns its state codec and action semantics. The ManiSkill recipe implements intermediate forks and adaptive sampling.

## Quickstart

Use Python 3.11 or newer. The core package has no third-party runtime dependencies. Run these commands from a source checkout to include the tests and recipes.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests that require optional training libraries skip when those libraries are absent.

### Try the allocator on CPU

Both states below start with the same target probability. One produces identical rewards and takes longer. The allocator learns to favor the other state while keeping both eligible.

```python
from roboareal.allocation import Allocator

budget = Allocator({"approach": "place", "after_grasp": "place"})
for _ in range(8):
    budget.observe("approach", [0, 0], [False, False], seconds=6.0)
    budget.observe("after_grasp", [0, 1], [False, True], seconds=2.0)

plan = budget.propose(seed=7)
q = plan["probabilities"]
assert q["after_grasp"] > q["approach"] > 0
print({state: round(p, 3) for state, p in q.items()})
```

This example uses synthetic feedback. The next example executes real simulator actions.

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
VARIANT=adaptive bash recipes/rua/train.sh --steps 12
```

The trainer creates a zero-delta LoRA adapter from the local model's tensor shapes. To continue an interrupted run, repeat the command with `--resume`. To seed a new experiment from a native checkpoint, pass `--initial /path/to/checkpoint`. For a different harness, supply an importable factory to `python -m roboareal.trainer` under torchrun.

**Live GPU validation.** Qwen3.5-9B completed 18 native updates on the independent contact recipe. Greedy task success on fresh seeds increased from 0/32 to 16/32. All 16 successes started at table height. The harder hovering state remains unsolved on that checkpoint. A separate Uni-Robot-Agent session run exercised two vLLM replicas, MCP and OpenPI. See the [training and profiling study](docs/rua-gpu.md) for commands, negative results and limits.

## Benchmarks

## Integrations

| To add or use | Start here |
| --- | --- |
| An agent harness | Implement `EpisodeHarness.run_episode(job)` in your adapter. [HarnessWorkflow](roboareal/backends/areal.py) submits jobs through AReaL's workflow executor. |
| A simulator | Implement the [environment protocols](roboareal/interfaces.py). Add a codec for supported decision boundaries and compare restored continuations against replay before enabling forks. |
| A training backend | Pass `--environment package.module:factory` to the [trainer CLI](roboareal/trainer/__main__.py). The factory accepts `(args, settings, traces)` and returns a `RolloutGroupBackend`. See [DecisionGroups](recipes/rua/learning.py) for the behavior-policy binding and trace format. |
| A learned tool | See the [OpenPI π0.5 worker](recipes/rua/pi05.py) for an example of a separate inference service operating alongside bounded Cartesian programs. |

The reference training pipeline uses AReaL v2.1.1, vLLM and LoRA. It pins a policy revision for each group, masks prompts and tool feedback, rejects stale groups, and journals checkpoints before publishing new weights. The wheel includes `roboareal`. Simulator recipes run from a source checkout.

## Documentation

The detailed deployment and experiment notes are in Chinese.







## Project status

Research prototype. Snapshot support is limited to compatible controllers at completed tool boundaries. Checkpoint transfer has been tested across GPUs on one simulator host with a remote controller. Migration between two independent simulator hosts remains unverified.
