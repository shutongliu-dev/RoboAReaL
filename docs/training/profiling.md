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
| Training rank | Collation, behavior scoring, update setup, forward/backward and optimizer stages. Each rank starts at the training interval’s reference time. |
| Group | Admission to completion. Independent groups share display lanes when their intervals do not intersect. The group label shows its behavior revision. |
| Slot acquisition | Time before an environment lease is granted, including cold worker creation. |
| Setup and launch | Time until the adapter is ready, then time until the agent process starts. |
| Agent | External process lifetime. A live process can be blocked waiting for a service. |
| Model | Calls retained for training, from recorder start to completion. Includes queueing. Excludes summaries after termination. |
| Tool and world | Tool handlers, physical steps and verified transition reuse. A tool can include simulator time. |
| Reset and recovery | Physical prefix preparation, recovery checkpoints and simulator replacement. |
| GPU | Whole-device utilization. The local clock used for raw GPU samples must match the training host time zone. |

For each stage, occupied time is the union of its measured intervals. Training overlap intersects each union with the union of training intervals. A tool can call a simulator while the trainer is active. Adding both percentages would double count the same wall time. The first and last recorded spans define the report window. `status --summary` also includes decisions about incomplete groups, so its denominator can differ.

### How much environment work overlaps training?

The **Environment requests** panel combines reset prefixes, physics, reused transitions, snapshots and recovery. Parallel calls and nested intervals count once. These spans include waiting and transport. The `environment_activity` section in `coverage.json` reports their union in seconds. When training spans exist it partitions the union into `during_train_s` and `outside_train_s`. If recorded model calls exist, `outside_train_and_recorded_model_s` further removes their union from the latter interval.

For example, [one historical LIBERO run](../benchmarks/libero-replay.md) recorded 222.54 seconds of environment requests, including 134.75 seconds during training. Only 21.84 seconds fell outside both training and timed model calls. Unmeasured calls, publication and other work can still overlap that time. Measuring how many seconds an optimization saves requires matched training runs.

## Attribute an expensive update

Both distributed training and offline `roboareal.trainer.scaling` record per-rank phase offsets using monotonic time. Click a stage to see the total input tokens on that rank, process CPU milliseconds and optional CUDA stream time. The CUDA markers query completion without an extra synchronization. Stream intervals include idle time and work dependencies. They do not measure kernel occupancy. Process CPU time can exceed wall time across threads.

The timeline aligns each rank's relative offsets to rank zero's start. Use these tracks to compare duration and stage balance. They cannot identify clock skew or prove the order of events on separate hosts. The `rank_phases` field in `roboareal status RUN --summary` gives per-rank timing percentiles for committed updates. Older runs omit it.

## Older runs

Current external rollout rows include compact call timings and token counts. A legacy run may have only process receipts and tool traces. In that case, the default report omits unavailable model spans. For trusted local training data with the original trace directories intact, add `--read-legacy-traces`. This option uses PyTorch's tensor-only reader on the CPU to recover retained call timings. It never loads policy weights or vision feature archives.

The report does not include raw actions, prompts, images, token IDs, command lines, arbitrary exception messages or model paths from external agents. It can contain tool names, agent names, rewards, device indices and precise times. Inspect it before sharing. Legacy decision traces may include task-provided node and resource labels.

## Fixed-group LoRA audit

Run in the training environment, with enough free VRAM to load the actor. Choose a non-constant rollout group collected at the initial revision. Keep the original directory and its trace store available.

```bash
python -m recipes.rua.projection_bench runs/experiment runs/audit \
  --group 0 --pairs 2 --gpu 0 --frozen-inputs
```

Each trial starts a new AReaL actor, captures the gradient before the optimizer step and writes the adapter. The order alternates within pairs. Both arms use response-only vocabulary projection. The control keeps forced input gradients. The alternate arm uses `options.frozen_inputs=true`. This opt-in setting is restricted to adapter-only training on Transformers backbones with verifiable non-reentrant checkpointing. It removes the extra input-gradient hooks installed around LoRA wrapping. It never detaches a layer's output. The rest of the graph still tracks trainable parameters. Different checkpoint settings across layers or unrecognized hook APIs reject the optimization.

The command writes `comparison.json` with rank timings, peak allocated memory, relative L2 error, cosine similarity and element counts for every pair of gradients and weight deltas. Without `--frozen-inputs` the benchmark compares dense and response-only projection. Add `--extra-gpus 1` instead to measure FSDP scaling. For ordinary recorded replay, omitted projection and input flags inherit the source run. Use `--no-response-logits` or `--no-frozen-inputs` for explicit ablations.
