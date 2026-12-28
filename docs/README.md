# RoboAReaL documentation

Start with the [CPU demo](guides/alpha.md) to fork a robot decision and verify the outcomes. For an existing agent, [preview a training job](guides/quickstart.md) before allocating GPUs.

## Connect an agent

| Task | Guide |
| --- | --- |
| Run an agent as a separate process | [Python and YAML](guides/quickstart.md) · [CPU example, Qwen Code and Uni-Robot-Agent](../examples/blackbox_agent/README.md) |
| Expose robot tools and collect rewards | [REST, MCP and model endpoints](guides/integration-guide.md) |
| Implement a simulator, transport or backend | [Extension interfaces](guides/developer-guide.md) · [Contributing](../CONTRIBUTING.md) |

## Train and evaluate

| Task | Guide |
| --- | --- |
| Train locally with vLLM | [Set up the trainer and simulator](guides/standalone.md) · [LoRA and full-weight publication](training/parameterization-and-weight-sync.md) |
| Train LIBERO with AReaL, FSDP and SGLang | [Native deployment and paired runs · 中文](training/native-areal-cluster.md) · [Launch configurations](../configs/cluster) |
| Compare policies across checkpoints | [Paired evaluation](training/evaluation.md) |
| Investigate a slow or interrupted job | [Profile the timeline](training/profiling.md) · [Checkpoint retention](training/checkpoints.md) |

## Run simulators

- [Save and restore physical state](simulation/physical-state.md) and [recover from a lost worker reply](simulation/simulator-recovery.md).
- [Configure local and remote workers](simulation/simulator-workers.md) and [reuse deterministic transitions](simulation/transition-reuse.md).
- [Build the LIBERO extension and compare execution modes](simulation/simulation-execution.md).

## Benchmarks

Each report links to its measurements. Replays measure simulator throughput. Learning curves and checkpoint timings come from separate training runs.

| Question | Report |
| --- | --- |
| Do faster controls preserve observations and outcomes? | [LIBERO replay and torque checks](benchmarks/libero-replay.md) |
| How did success change across two training seeds? | [LIBERO bowl transfer](benchmarks/libero-training.md) |
| How do replicas and scheduling affect live rollouts? | [ManiSkill throughput and training time](benchmarks/runtime-systems.md) |
| What survives a restart and which costs count? | [Native AReaL sampling and recovery](benchmarks/native.md) |

Run the offline checks from the repository root with standard Python.

```bash
python -IS docs/evidence/replay/verify.py
python -IS docs/evidence/native/verify.py
python -IS docs/evidence/native/verify_restart.py
```
