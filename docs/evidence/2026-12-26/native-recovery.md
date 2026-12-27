# Restarting native LoRA training on one H100

AReaL recovered a Qwen3.5-4B LIBERO run after an interrupt during sampling. Both runs resumed from the first published checkpoint and finished all three updates. Omitting the frozen parameters cut the last DCP data file from **10.36 GB to 5.63 MB** and reduced median checkpoint time by **72.6%** in these runs.

| Metric | [Full DCP](https://github.com/shutongliu-dev/RoboAReaL/commit/d4d04fbf79221a9222ca200e6565e53b4f398cb8) | [Compact DCP](https://github.com/shutongliu-dev/RoboAReaL/commit/84c60d2d1e395ea6b990d4fe3dd34b4edaee3d41) |
| --- | ---: | ---: |
| Frozen parameter bytes | 10,351,071,220 | 0 |
| LoRA parameter bytes | 1,381,336 | 1,381,336 |
| Optimizer bytes | 4,249,954 | 4,249,954 |
| Last DCP data file in bytes | 10,356,702,510 | 5,631,290 |
| AReaL checkpoint time in seconds, in step order | 28.05, 30.27, 22.35 | 7.27, 7.68, 7.90 |
| Median in seconds | 28.05 | 7.68 |
| Trained groups / episodes | 6 / 18 | 6 / 18 |
| Trained response tokens | 3,838 | 5,946 |
| Maximum policy lag | 0 | 0 |

[Measurements and policy hashes](native-recovery.json) cover two runs on a shared H100 80 GB with the same base weights, initial LoRA weights, training settings and seed. Sampling produced different trajectories. The timing is AReaL's `timeperf/checkpoint_for_recover` over three saves per run. The size is the final `*.distcp` payload, with entries grouped by key from PyTorch's DCP metadata. It excludes the base model installation, manifests, scheduler state, adapter archives and logs. Neither measurement estimates total training speedup.

These snapshots were archived on Windows. The four native C++ source and header files used CRLF line endings. The recorded source hashes include those exact bytes. The Git tree IDs identify the original LF blobs. Later archives use LF on both platforms.

### Check the archived results offline

From the repository root, run `python -S docs/evidence/2026-12-26/verify.py`. The [script](verify.py) recomputes the DCP byte totals and median save times. It checks that the failed launch contributes to the time through publication 17 and that the abandoned update contributes no trained tokens. It also checks the [diagnostic panel](native-smoke.md#small-held-out-diagnostic) by case index. These checks use the published JSON files. Verifying weight contents or replaying the trajectories requires the original run artifacts.

## What survived the interrupt

Each first launch recorded a failure after SIGINT. We waited for shutdown and restarted with the same configuration. The two ledgers report `recovered=1`, followed by publications 2 and 3. All four adapter revisions including the initial one passed the digest checks. Both runs passed the controller, learner and rollout consistency checks.

During the original interrupt the proxy timed out while joining its thread and the actor reported a CUDA error during shutdown. With the fixes, closing the proxy signals running agent processes to exit. The single-rank actor restores suspended GPU allocations before freeing its tensors. Neither failure recurred during the second interrupt or normal shutdown.

[Two-rank CPU FSDP regression](../../../tests/test_native_update.py) reloads both formats into freshly initialized models. It checks a tied frozen parameter, a persistent buffer, the trainable parameter and the next AdamW update against uninterrupted execution with zero tolerance. A [Qwen3.5-4B CPU check](../../../tests/test_native_checkpoint_cpu.py) verifies adapter reconstruction with the real model. The GPU runs test continued training after a controlled interrupt. They do not test node loss or cross-host recovery.

## Repeat the restart check

Follow the [native setup](../../native-areal-cluster.md#一条命令完成配对实验). Pick an assigned, idle GPU and a fresh trial name. Keep the same model files and output directories throughout.

```bash
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
trial=libero-recovery-check
python -m roboareal.cli cluster --config configs/cluster/libero-1gpu.yaml \
  trial_name="$trial" seed=812 +total_train_steps=3 \
  train_dataset.path=libero-robot.json train_dataset.batch_size=2 \
  recover.mode=on +recover.freq_steps=1
```

After the first recovery generation is published and sampling resumes, press Ctrl-C once. Wait for the workers to exit, then repeat the command unchanged. Check the completed run with

```bash
python -m roboareal.cli cluster-report "$AREAL_ROOT/robot/robo_libero/$trial" --require-updates 3
```

The [controller](../../../roboareal/rollout/trial.py) verifies the original model manifest on restart. The [actor](../../../roboareal/trainer/robot_actor.py) restores trainable parameters, persistent buffers and optimizer state through AReaL's DCP state interface. Use the complete trial and checkpoint directories for recovery. A published adapter alone is sufficient only for inference with the matching base model.

## Recovering a timed-out publication

During a separate [Reference run](https://github.com/shutongliu-dev/RoboAReaL/commit/f975264f73a832f670c2cb5e043abe926a69337f) the optimizer finished update 17, but the controller timed out publishing its weights. **AReaL restored revision 16 and published a fresh revision 17.** Both launches used the same code, model, settings and H100. The [incident record](native-publication.json) ends at that publication, partway through a 32-update run.

| Observation | Result |
| --- | ---: |
| Controller time through publication 16 | 8,989.10 s |
| First launch including the failed publication and shutdown | 11,400.25 s |
| Restart to recovery record for revision 16 | 95.07 s |
| Restart to publication 17, including sampling and learning | 1,441.13 s |
| Total controller time through publication 17 | 3.57 GPU-hours |
| Retained updates and trained episodes | 17 and 408 |
| Groups at policy lag zero | 136 of 136 |

The first launch included a 600-second RPC timeout. We interrupted shutdown after the timeout and repeated the study command. The ledger records the interrupt and the full duration of that launch. Time between launches is excluded. The rate through update 16 was **6.41 updates/hour**. Through update 17, including the failed attempt and recovery, it was **4.77 updates/hour**. These are two points on one run.

The two archived adapters labeled 17 have different digests. During the first attempt, the serving registry listed the new alias but the controller never recorded a publication. The first adapter (`ac84926ca2d3`), its eight groups and 7,553 response tokens are excluded from the retained steps. The retry (`f5036fa89184`) used eight fresh groups and 10,752 response tokens. We checked all 18 retained adapter digests, including initialization, against the ledger. A serving alias alone cannot identify the published policy.

### What blocked publication

SGLang 0.5.10.post1 rejected two requests at the exact 24,576-token limit. They requested 23,617 + 959 and 23,619 + 957 tokens. The rollout controller discarded their groups. We reproduced a second failure in the installed SGLang tokenizer and adapter registry. Each rejected request kept an adapter reference, blocking a later unload. An update can register the new adapter before it finishes unloading the old one.

The [larger serving window](https://github.com/shutongliu-dev/RoboAReaL/commit/97e5ccd3cfe31481f32cb3bf66f7eef83b511ed9) kept the logical training limit unchanged. A separate H100 regression accepted 23,617 input tokens and generated all 959 requested tokens. The [pre-dispatch cleanup](https://github.com/shutongliu-dev/RoboAReaL/commit/dc3d502ed4e2427348eb5c8e2489c3c60a9df249) also passed a CPU check against the installed registry. After 16 rejected requests, an independent live reference still held the adapter until its release. The interrupted run and its restart used the original build throughout.

### Where the first 16 updates spent time

Of 561 settled groups, 128 had different rewards within the group, 432 had equal rewards and one failed. Each update used eight groups of three episodes. Update 16 alone needed 144 groups. Across those 16 updates the controller waited 5,227.81 seconds for sampling.

We intersected environment activity from 1,683 gateway traces with those wait windows and merged concurrent intervals. At least one environment request was active for **1,622.93 seconds**, 31.0% of the wait and 18.1% of elapsed controller time. Environment work can overlap model generation. This measurement does not predict the time saved by faster simulation. To inspect the same intervals on another single-host trial, run

```bash
python -m roboareal.cli cluster-report "$AREAL_ROOT/robot/robo_libero/$trial" --rollout-timing
```

The [follow-up through revision 20](../2026-12-27/native-restart.md) separates controller timeouts from agent timeouts. It also reports an H100 test of text and image rejection followed by a successful adapter unload.
