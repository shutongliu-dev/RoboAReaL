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
