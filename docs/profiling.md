# Trace a training run

Export an offline HTML view, a Perfetto trace and numeric coverage measurements. Use a new output directory for each report you want to keep.

```bash
roboareal report runs/experiment --output runs/profile
```

In Python, call `job.report("runs/profile")` on the same `RoboAReaL` job. The command and SDK work without a model server or a browser on the training host. Copy `timeline.html` to a laptop and open it locally. It has no remote dependencies. `timeline.json` is the trace. `coverage.json` contains aggregate timings.

## Read the timeline

Select a rollout group to zoom in. Click a bar for its version, duration and other recorded fields. The trainer stays visible while inspecting a group. Toggle tracks, zoom or pan to inspect concurrent work. The tables below the timeline always summarize the whole captured run.

| Track | Scope |
| --- | --- |
| Trainer | Committed training and publication intervals. Separate lanes show digest, checkpoint I/O, verification and weight synchronization when measured. |
| Group | Admission to completion. Independent groups share display lanes when their intervals do not intersect. The group label shows its behavior revision. |
| Slot acquisition | Time before an environment lease is granted, including cold worker creation. |
| Setup and launch | Time until the adapter is ready, then time until the agent process starts. |
| Agent | External process lifetime. A live process can be blocked waiting for a service. |
| Model | Calls retained for training, from recorder start to completion. Includes queueing. Excludes summaries after termination. |
| Tool and world | Tool handlers, physical steps and verified transition reuse. A tool can include simulator time. |
| Reset and recovery | Physical prefix preparation, recovery checkpoints and simulator replacement. |
| GPU | Whole-device utilization. The local clock used for raw GPU samples must match the training host time zone. |

For each stage, occupied time is the union of its measured intervals. Training overlap intersects each union with the union of training intervals. A tool can call a simulator while the trainer is active. Adding both percentages would double count the same wall time. The first and last recorded spans define the report window. `status --summary` also includes decisions about incomplete groups, so its denominator can differ.

## Older runs

Current external rollout rows include compact call timings and token counts. A legacy run may have only process receipts and tool traces. In that case, the default report omits unavailable model spans. For trusted local training data with the original trace directories intact, add `--read-legacy-traces`. This option uses PyTorch's tensor-only reader on the CPU to recover retained call timings. It never loads policy weights or vision feature archives.

The report does not include raw actions, prompts, images, token IDs, command lines, arbitrary exception messages or model paths from external agents. It can contain tool names, agent names, rewards, device indices and precise times. Inspect it before sharing. Legacy decision traces may include task-provided node and resource labels.

## Example

The [LIBERO profile](evidence/2026-12-15/bench/dashboard67/coverage.json) covers 36 updates, 60 completed groups, 180 agent lifetimes, 926 retained model calls and 1,129 tool invocations. Training occupied 1,818.4 seconds. Agents ran during 691.6 seconds of that interval (38.0%), including 474.1 seconds with recorded model calls. The trainer's p50 step was 29.34 seconds and its p95 was 226.32 seconds. An overlapping service does not establish which component caused a delay. Measure the individual training stages and identify other work on the device before attributing a slowdown.
