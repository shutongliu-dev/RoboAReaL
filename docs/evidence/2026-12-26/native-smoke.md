# Native LIBERO training on one H100

AReaL 2.1.1 completed three optimizer updates on one H100 80 GB. The actor and SGLang shared the device through the native local scheduler. Qwen Code and Uni-Robot-Agent (URA) ran the LIBERO bowl transfer task using Qwen3.5-4B. The controller ran for **340.10 s**, including initialization and shutdown.

[Machine-readable results](native-smoke.json) include the base model revision, runtime versions, experiment and source digests, LoRA digests, and counts from the controller, learner and simulator records. The training source was [6391016](https://github.com/shutongliu-dev/RoboAReaL/commit/639101678749e8ccd2e7e164f082bfcee8e8cc50). We cross-checked the training mix by joining episode dispatch IDs to the published optimizer steps.

| Published policy | Policy used to collect both groups | Trained episodes | Response tokens | Gradient norm | Elapsed at publication |
| --- | --- | ---: | ---: | ---: | ---: |
| v1 | v0 | 6 | 1,340 | 0.06006 | 221.57 s |
| v2 | v1 | 6 | 1,383 | 0.06201 | 275.42 s |
| v3 | v2 | 6 | 1,658 | 0.05371 | 323.47 s |

**The learner consumed all six groups at lag zero.** Each step changed the adapter digest. Four more groups had identical rewards within the group and were filtered before training. There were no failed, stale or cancelled groups.

| Agent | Episodes sampled | Tool calls | Physics steps | Episodes used in updates |
| --- | ---: | ---: | ---: | ---: |
| Qwen Code | 21 | 121 | 1,056 | 18 |
| URA | 9 | 36 | 558 | 0 |

All three URA groups had equal rewards. A successful rollout alone does not guarantee that a client supplied training signal. The report exposes the difference through `by_agent` and `training_mix.by_agent`.

## What the hardware test checks

The [SGLang test](../../../tests/test_native_sglang_gpu.py) used the archived v0 and v1 adapters with a fixed red image and greedy decoding. Each version identified the color. For both versions the answer and the 12 leading first-token log probabilities matched exactly before and after releasing and restoring GPU memory. The two versions produced distinct log probabilities. Loading v0 again reproduced the original values.

## Small held-out diagnostic

vLLM served the archived v0 and v3 adapters on the same base model. We used the Reference simulator, paired sampling seed 731 and four held-out demonstrations for both clients. All 16 records passed the panel audit. The [case records](held-out-smoke.json) use zero-based indices in the full 68-case panel.

| Held-out demonstration | Full panel indices | v0 successes | v3 successes |
| --- | --- | ---: | ---: |
| 16 | 0, 1 | 2/2 | 1/2 |
| 38 | 44, 45 | 2/2 | 2/2 |
| 39 | 46, 47 | 0/2 | 2/2 |
| 46 | 60, 61 | 1/2 | 2/2 |
| **Total** | | **5/8** | **7/8** |

We chose these cases to exercise startup and a previously troublesome part of the panel. Three outcomes improved and one regressed. This selection is too small and targeted to estimate a learning gain.

## Eight groups per update

The Integrated simulator completed the paired study's three-update preflight on **one H100 at the full batch size of 24 training episodes**. This was a separate run at [f975264](https://github.com/shutongliu-dev/RoboAReaL/commit/f975264f73a832f670c2cb5e043abe926a69337f), after restricting URA to the episode's robot tools. [Download the aggregate measurements](native-eight-groups.json).

The sampler returned 49 groups of three episodes. Rewards varied within 24 groups. The learner trained on all 72 episodes in those groups and skipped 25 groups in which every reward was equal. All 24 groups used the latest policy. No group failed, expired or was cancelled. We matched the 72 episode receipts to published steps and recomputed the weight digest of each archived adapter, including v0.

| Update | Qwen Code episodes | URA episodes | Model calls used | Input tokens including responses | Response tokens in loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 12 | 134 | 389,275 | 5,936 |
| 2 | 12 | 12 | 190 | 764,777 | 8,317 |
| 3 | 9 | 15 | 152 | 530,051 | 9,552 |
| **Total** | **33** | **39** | **476** | **1,684,103** | **23,805** |

Two measurements show where the work went.

- **Simulation.** The worker reused camera images on 145 of 147 resets. It reused 6,382 of 9,784 recorded control steps across 533 action chunks. These are counts over sampled episodes, including filtered groups. Cache hits do not quantify time saved.
- **Learning.** The AReaL actor processed one model call per microbatch. The unpadded lengths matched between the probability pass and the training pass. The table counts each call once. Recomputing probabilities accounted for 167.94 of 1,124.26 controller seconds. That interval is included in the training phase. Any time saved by reusing the training forward needs a separate measurement.

The robot can finish the task while its client is still talking. Of the 61 sampled Qwen Code episodes that reached the conversation limit, 48 had already succeeded and 13 had not. All seven URA episodes that reached the limit were unsuccessful. `cluster-report` now shows these counts in `truncated_outcomes`. The simulator determines the binary reward in each case.

The short evaluation ran both clients on demonstration 16 with the Reference simulator. It recorded 0/2 successes at v0 and 1/2 at v3. These four cases check the evaluation path only. They do not enter either arm of the 68-case comparison.

To reproduce the training configuration, use the command below in the original checkout and [configured environment](../../native-areal-cluster.md#一条命令完成配对实验). Use a fresh trial name and the index of your assigned GPU.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
python -m roboareal.cli cluster --config configs/cluster/libero-1gpu.yaml \
  trial_name=smoke-1 seed=812 +total_train_steps=3 train_dataset.path=libero-robot.json
python -m roboareal.cli cluster-report "$AREAL_ROOT/robot/robo_libero/smoke-1" --require-updates 3
```

## Run the two-group check

Follow the [environment setup](../../native-areal-cluster.md#一条命令完成配对实验), set `AREAL_ROOT` to a writable absolute path, and select an assigned idle GPU. The example uses GPU 1. Give each new run a fresh trial name.

```bash
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
trial=one-card-check
python -m roboareal.cli cluster --config configs/cluster/libero-1gpu.yaml \
  trial_name="$trial" seed=812 +total_train_steps=3 \
  train_dataset.path=libero-robot.json train_dataset.batch_size=2
run="$AREAL_ROOT/robot/robo_libero/$trial"
python -m roboareal.cli cluster-report "$run" --require-updates 3
ROBOAREAL_TEST_SGLANG_TRIAL="$run" \
  python -m unittest discover -s tests -p test_native_sglang_gpu.py -v
python -m roboareal.cli evaluate "$run" --output "$AREAL_ROOT/diagnostic-panel" \
  --policy-gpu 1 --render-gpus 1 --port 29992 --steps 0 3 \
  --seeds 16 38 39 46 --sampling-seed 731 --agent-workspace "$AREAL_ROOT/diagnostic-cases"
```

This diagnostic used the Integrated simulator with two accepted groups of three episodes per update. The paired study uses eight groups per update. The short run establishes that newer weights reach subsequent sampling and training. Estimating training speedup, learning quality and multi-GPU scaling requires separate measurements. The exact trajectories and wall times can vary on a shared host.
