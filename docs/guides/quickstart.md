# Start training an existing agent

RoboAReaL connects a process that calls an OpenAI-compatible model endpoint to an AReaL actor. It records the responses that led to each simulator outcome and publishes a new version for the next group. Your program owns its prompts, tool semantics, planning loop and stopping rules.

## Install the client

For a first run, use `python scripts/install_alpha.py` in the checkout. It installs the client into a new environment and runs a CPU-only example. See the [Alpha guide](alpha.md) for expected output and the offline and Docker commands. Use a separate development environment for the editable install below.

Use Python 3.11 or newer. A source checkout includes the example projects, recipes and tests. The wheel contains only the framework. You can validate a job on a laptop without PyTorch or a model download.

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m pip install -e '.[yaml]'
python -S -m unittest discover -s tests
roboareal --help
```

## Use an existing command

An agent that owns its simulator can run as a subprocess. Supply its command as an argument list and a trusted project function to grade its outcome. For a minimal local plan check use an existing folder for `model`. Training requires real weights and the runtime dependencies below.

```python
import sys
from roboareal import RoboAReaL

job = RoboAReaL(
    config=dict(
        model=".", output="runs/my-first-job",
        actor_gpus=[0], inference_gpus=[1], render_gpus=[1],
        training=dict(steps=4, group_size=2, max_groups=24, max_model_len=24576),
        options=dict(workers_per_gpu=4, concurrent_groups=2),
    ),
    agent=[sys.executable, "-m", "my_project.agent"],
    tasks=[{"seed": 17}, {"seed": 18}],
    reward="my_project.scoring:grade",
)
print(job.plan())
```

`plan()` checks configuration, paths and device assignments without importing your project, allocating devices or creating files. Replace `my_project` with an installed package. From a normal Python module you can also pass importable top-level functions directly. The equivalent JSON or YAML uses one `agent` mapping.

```yaml
model: ${MODEL}
output: ${OUT}
actor_gpus: [0]
inference_gpus: [1]
render_gpus: [1]
training:
  steps: 4
  group_size: 2
  max_groups: 24
  max_model_len: 24576
options:
  workers_per_gpu: 4
  concurrent_groups: 2
agent:
  command: [python, -m, my_project.agent]
  tasks: [{seed: 17}, {seed: 18}]
  reward: my_project.scoring:grade
```

Every group uses one task, chosen by cycling through this list. Agent processes get separate working directories by default. For an uninstalled script, use an absolute executable and script path. If you override `agent.cwd`, write run-specific files to `ROBOAREAL_AGENT_DIR`. Avoid embedding keys in command arguments or configuration. The controller records both for reproducibility. Run trusted agents and adapters only.

| Agent input | How to use it |
|---|---|
| `OPENAI_BASE_URL` and `OPENAI_API_KEY` | Let the OpenAI SDK read them from the process environment. Use the supplied endpoint for every trained call. |
| `ROBOAREAL_MODEL_NAME` | Pass this exact behavior alias in each chat request. |
| `ROBOAREAL_AGENT_CONTEXT` | Read this JSON file for the task, session ID and negotiated capabilities. |
| `ROBOAREAL_GATEWAY_URL` and `ROBOAREAL_GATEWAY_TOKEN` | Connect to the episode's tool service when using managed tools. |
| `ROBOAREAL_AGENT_DIR` | Private process artifacts, including stdout and stderr. |

The reward hook takes `(episode, process)` and returns a finite number. For a simulator run by the agent, use your project's trusted evaluator on the saved execution trace. A managed environment can supply its own score, for example `return float(episode.observation["success"])`. Never accept the model's assertion of success as an independent check. The run must produce captured model calls. A failed subprocess or timeout is distinct from a completed low-reward attempt.

| Optional project function | Signature and responsibility |
|---|---|
| `environment` | `(slot, gpu) -> adapter` creates one reusable simulator per slot. Each task then needs an integer seed. |
| `setup` | `(episode)` registers tools in the session gateway and can register cleanup with `episode.on_close`. Call `episode.finish()` when physics reaches its terminal state. |
| `evaluation_tasks` | `(seeds) -> iterable[dict]` supplies held-out tasks. The command adapter rejects identical training tasks. Check scene and distribution overlap in your project. |

If the simulator needs another Python environment, add `workers` next to `environment` in Python or YAML. Each worker loads the factory on its own host. See [simulator processes, placement and failover](../simulation/simulator-workers.md).

A custom adapter can additionally own the task generator, reset plan, per-agent capability negotiation and resource pool. See the [two-agent ManiSkill example](../../examples/blackbox_agent/manipulation.py) and the [environment and tool contracts](integration-guide.md). Choose either the `agent` mapping or a `rollout` factory.

## Run a real training job

On Linux, follow the [runtime setup](standalone.md#runtime-environments) for AReaL 2.1.1, vLLM 0.20.2 and a matching CUDA stack. The tested recorder captures Qwen3.5 image inputs and OpenAI chat responses. A different VLM needs compatible token and image collation. The default adapter is a Qwen3.5 LoRA. See [parameterization](../training/parameterization-and-weight-sync.md) to select other layers or full training.

The checked-in [four-update recipe](../../configs/external-cube.json) uses real ManiSkill, Uni-Robot-Agent and Qwen Code. Set `MODEL` to a local Qwen3.5-9B checkpoint, `MANISKILL_PYTHON` to the simulator interpreter, `URA_ROOT` and `URA_PYTHON` to the Uni-Robot-Agent checkout and interpreter, and `QWEN_CLI` and `NODE_BIN` to the Qwen Code JavaScript entry and Node executable. Use a private directory with hard link support. Check GPU availability and port 29842.

```bash
export PYTHONPATH="$PWD:$URA_ROOT:$PYTHONPATH"
export OUT="$PWD/runs/cube" TRAIN_GPU=0 POLICY_GPU=1
roboareal train --config configs/external-cube.json --dry-run
roboareal train --config configs/external-cube.json --max-restarts 2
roboareal status "$OUT" --summary
roboareal report "$OUT" --output "$OUT-profile"
roboareal verify "$OUT" --all
```

A successful process exit may mean the group budget was exhausted. Check the number of updates before selecting evaluation steps. A single group with equal rewards contributes no update for this recipe. A full-weight checkpoint requires enough space for model and optimizer files.

```bash
roboareal evaluate "$OUT" --output "$OUT-eval" --steps 0 4 \
  --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" --seeds 201 202 203 204
roboareal compare "$OUT-eval"
```

For a paired sampling schedule, add `--sampling-seed 731` to each vLLM evaluation. Run again with a new output folder and compare the two with `roboareal compare runs/repeat --against runs/first`. [Paired evaluation](../training/evaluation.md) describes what a matched request controls and how to inspect differences.

## Resume a run

For an interrupted local job, reuse the original configuration, output directory and environment. Check the latest committed update before resuming.

```bash
roboareal status "$OUT" --summary
roboareal train --config configs/external-cube.json --resume --max-restarts 2
```

In Python, call `job.train(resume=True, max_restarts=2)`. Use `evaluate --resume` only with the same panel. For native LIBERO runs, repeat the [original study command](../training/native-areal-cluster.md#一条命令完成配对实验) from the same source revision.

See [checkpoint retention](../training/checkpoints.md) to preview old payloads and protect versions needed for evaluation.

Open `timeline.html` in the profile directory to inspect groups, tool calls, model time and overlap with training. The [report guide](../training/profiling.md) explains the measurements.

See [benchmark results](../../README.md#benchmarks), [LIBERO state and training recipe](../benchmarks/libero-training.md), [recovering a lost simulator reply](../simulation/simulator-recovery.md) and [multi-GPU deployment](../training/native-areal-cluster.md).
