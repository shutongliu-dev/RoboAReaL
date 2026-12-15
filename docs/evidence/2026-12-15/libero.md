# LIBERO contact, state reuse and policy learning

[Configuration](../../../configs/libero-transfer.json) · [Adapter](../../../examples/blackbox_agent/libero_transfer.py) · [Training](evidence/lib-transfer.json) · [Audit](evidence/verify-lib-transfer.json) · [Matched evaluation](evidence/lib-combined.json)

## What the policy learns

The experiment starts during a manipulation in [LIBERO Spatial](https://github.com/Lifelong-Robot-Learning/LIBERO). The stock task is to place the black bowl from the center of the table on the plate. We restore the recorded initial state and play demonstration actions up to index `first_close + 14` (exclusive). The initial contact can vary. The continuation policy has to finish the transfer. This is a single-task continuation benchmark. It does not test grasping from reset, new objects or new instructions.

Two external programs, Uni-Robot-Agent CodexAgent and Qwen Code, keep their own loops and tool history. They see live 160 × 160 scene and wrist views and the arm state. They can observe, submit up to two calls per program or finish. The five bounded calls are `lift`, `transfer`, `lower`, `release` and `hold`. The controller includes a fixed destination on this layout. The agent never sees the remaining demonstration, privileged contact or object poses. Reward is the simulator success bit. We keep turn-limited attempts in the denominator, even if the agent fails to finish gracefully after the simulator has already succeeded. A process crash or timeout is an infrastructure failure.

### Training and held-out cases

One actor GPU updated a Qwen3.5-4B LoRA. A second GPU served vLLM with six resident environment slots. Each group had three episodes with one scene, agent and version. The two slots for groups alternated agents. The schedule wrapped around training demo IDs 0–15. Of 60 completed groups, 23 had constant reward, one exceeded the lag budget and 36 trained the model. Ten updates used the current policy and 26 were one version behind. The optimizer and RNG were restored following an interruption after v27.

| Update | URA | Qwen Code | Total | Gained / lost vs v0 | Change in success, paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 20/34 | 12/34 | 32/68 | 0 / 0 | reference |
| 12 | 23/34 | 17/34 | 40/68 | 21 / 13 | +11.8 pp [−2.9, 27.9] |
| 24 | 24/34 | 22/34 | 46/68 | 23 / 9 | +20.6 pp [5.9, 35.3] |
| 36 | 25/34 | 17/34 | 42/68 | 17 / 7 | +14.7 pp [1.5, 27.9] |

The [first panel](evidence/lib-panel.json) covers IDs 16–31. The [additional panel](evidence/lib-confirm.json) covers IDs 32–49. Results pair both agents on each of the 34 held-out IDs and bootstrap the IDs 5,000 times. The intervals describe variation among these scenes, conditional on one training run and one rollout per cell. They do not measure training-seed uncertainty or correct for checkpoint selection. v24 is the highest observed score. v36 is the planned endpoint. The Qwen Code process reached its turn limit on 31–33 of 34 attempts per checkpoint. Its final simulator state determines the outcome.

Across 180 training episodes, the agents executed 11,472 post-reset control steps. A total of 926 calls were retained at collection and 353 post-terminal calls were excluded. Training used 568 calls with 43,388 supervised response tokens, zero supervised context positions and 2,514 image references with 2,184 processor cache hits. The observed 2,223.87 s includes interruption time and excludes startup and separate evaluation. Median episode latency was 14.64 s, p95 was 28.57 s and p99 was 75.10 s. An extra telemetry process survived the interruption for part of this run, so device sample counts and utilization means should not be used for scaling claims.

### Independent training repeat

[Training](evidence/librep.json) | [36 verified checkpoints](evidence/verify-librep.json) | [Held-out counts](bench/librep-eval/evaluation.json) | [Paired statistics](evidence/librep-panel.json)

We repeated the recipe with `training.seed=2027` and fresh output and initial adapter directories. The configurations match after removing those paths and the seed. The second run completed 62 groups (186 episodes) and 36 optimizer updates without a restart. The two panels have the same task hash, including the agent and initial scene in each case.

| Update | URA | Qwen Code | Total | Gained / lost vs own v0 | Change in success, paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 25/34 | 16/34 | 41/68 | 0 / 0 | reference |
| 12 | 22/34 | 17/34 | 39/68 | 12 / 14 | -2.9 pp [-20.6, 14.7] |
| 24 | 27/34 | 20/34 | 47/68 | 14 / 8 | +8.8 pp [-4.4, 23.5] |
| 36 | 26/34 | 16/34 | 42/68 | 15 / 14 | +1.5 pp [-16.2, 19.1] |

Both adapters started with all 12 LoRA B matrices equal to zero. The initial parameter digests differ because the A matrices are initialized separately. Evaluation inherited the provider seed configuration and ran concurrent agents without a shared per-request seed schedule. The original panel was split across separate processes, while the repeat evaluated all four checkpoints in one process. Even the initial policies differed by nine observed successes. We cannot attribute that gap to training. The second run reached the same final count, but it did not reproduce the first run's gain. Neither the observed peaks nor the timing difference establish an improvement in time to accuracy.

## Two-rank full-parameter regression

[Training receipts](evidence/lib-full.json) · [Verification of all four versions](evidence/verify-lib-full.json)

Three Qwen Code episodes in the first non-constant group produced 5, 6 and 6 calls. Each started with pure text and then invoked the vision encoder. Splitting the combined 17 calls by length alone gave equal row counts but different sequences of FSDP collectives. One rank was already gathering log probabilities while its peer was still inside the final forward. Neither of the first two attempts committed an update.

We partition text and image calls separately, dividing existing loss masks when required. After AReaL sorts by length, we restore the same modality order on every rank and compose the inverse permutation used to return scores. Mixed distributed groups use one call per microbatch. Each target contributes once. Insufficient target tokens or a mismatched layout produces an explicit error before the model forward.

Resuming the same group committed four updates over 51 completed episodes with 3,323 control steps. There were 13 constant-reward groups. Three updates had zero lag and one lagged a single revision. The actor trained on 4,566 response tokens across 59 calls, including 47 visual calls. No context tokens entered the loss. Median on-policy log-probability MAE was 0.03746. Wall time includes the two failed attempts. Use this run to check correctness, not speed.

[A reload check](bench/lib-full-panel/evaluation.json) served the starting and final checkpoints in separate vLLM processes. The held-out panel on IDs 16–19 returned 3/8 and 5/8. Each server used an evaluation-only registry. This small check exercises loading an older full policy after the training registry has advanced. It is too small to establish a learning effect.

To reproduce from the base recipe, select two actor GPUs and one separate inference/render device. Use `parameterization={"method":"full"}`, training seed 2028, 4 steps, 30 groups maximum and learning rate 0.000002. Remove `max_loras_per_batch` and `vllm_compilation` from `options`. Set `weight_chunk_mb=256` and `overlap_checkpoint=true`. The run used a private memory-backed filesystem with space for all four checkpoints.

## How the reset was validated

We took the midpoint of the first and last close commands on eight demonstrations in each of three Spatial bowl tasks (center, cookie box and ramekin). All 24 checkpoints had contact. For this **separate state test only**, the replay uses the recorded suffix. We compare observations at chunk boundaries and final state hashes. Two local processes used CPU MuJoCo physics and different GPU renderers. This is a same-host migration check.

The state includes the [MuJoCo integration state](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#integration-state) and wrapper state. A persistent reset initially restored the physics but carried over a gripper command accumulator. Replaying from the original start matched in only [8/24 cases](bench/lib24/data.json), even though 23/24 still succeeded. Reset now restores that accumulator. Omitting it on purpose still fails the equivalence check.

| Path after fix | Exact, chunk 10 | Median preparation | Exact, chunk 100 | Median preparation |
|---|---:|---:|---:|---:|
| Replay prefix | 24/24 | 1,496 ms | 24/24 | 1,433 ms |
| Restore locally | 24/24 | 10.71 ms | 24/24 | 11.02 ms |
| Restore on peer | 24/24 | 9.41 ms | 24/24 | 12.91 ms |
| Drop gripper memory | 0/24 | 10.06 ms | 0/24 | 10.31 ms |

[Chunk 10](bench/lib24fix/data.json) · [Chunk 100](bench/lib24bulk/data.json). Snapshot cost is separate (median 0.82 and 0.90 ms). Chunk size changes the number of rendered observations. Match rates apply within each configuration.

## Does a faster reset speed up the whole workload?

[Warm repeated variants](bench/setupA/report.json) · [Reversed order with lookahead](bench/setupB/report.json) · [Benchmark](../../../recipes/libero/setup_bench.py)

In the second experiment three parallel workers run eight setups with a fixed continuation, for 24 episodes per sweep. Two sweeps per variant ran in forward then reverse order. The group cache starts empty each time. Lookahead uses one extra simulator to prepare the next prefix concurrently. Each variant achieved 18/24 with matching trajectories.

| Variant | Foreground workers + preparation | Elapsed times | Prefix steps avoided per sweep |
|---|---:|---:|---:|
| Independent replay | 3 + 0 | 22.21, 20.34 s | 0 |
| Share the cold reset | 3 + 0 | 23.45, 19.37 s | 858 |
| Share and prepare ahead | 3 + 1 | 15.36, 12.46 s | 858 |

The cold cache saves physics work but its peers wait for the first setup. Mean sweep time was essentially unchanged. Lookahead served 21 of 24 foreground requests from the cache and reduced mean wall time by 34.6%. These numbers exclude policy inference and learning. They cannot estimate time to accuracy.

## Reuse after the policy takes control

[Logged command choices](bench/transition65/choices.json) · [Per-group timings and digests](bench/transition65/report.json) · [Cache contract](../../transition-reuse.md)

The original 36-update run produced 60 complete groups of three agents. We replayed their 636 executed commands through the LIBERO tool handlers with three persistent workers and a single rendering GPU. Both arms used a 16 MiB cache for initial states. One arm also used a separate 16 MiB cache for verified simulator transitions. The order alternated per group and reversed for the second pass. Each pass began with fresh caches.

| Pass | Direct execution | Transition reuse | Direct p95 group | Reuse p95 group |
| --- | ---: | ---: | ---: | ---: |
| A | 99.91 s | 79.17 s | 2.55 s | 2.48 s |
| B | 100.42 s | 80.31 s | 2.72 s | 2.73 s |

Across the two passes, throughput went from **1.80 to 2.26 episodes/s (+25.6%)**. Each pass avoided 311 of 636 motion calls and 6,552 of 11,472 post-reset controls (57.1%). Of those 311 calls, 56 shared a computation that was still in flight. Each arm matched all 180 recorded success flags and step counts. Across arms and repeats, all per-command observation and final state hashes matched. The cache held 4,497,383 logical bytes including key charges, with no evictions.

The p95 group latency did not improve consistently. Workers can wait on an in-flight computation, and each caller still executes terminal commands. The panel repeatedly uses 16 starting demonstrations. Hit rates depend on that repetition and the discrete program vocabulary. These timings include resets, gateway work and verification. They exclude model inference, learning and service startup. No end-to-end training speedup follows from this experiment alone.

```bash
python -m recipes.libero.transition_bench docs/evidence/2026-12-15/bench/transition65/choices.json \
  "$LIBERO_DATA" runs/transitions --python "$LIBERO_PYTHON" --gpus 0 --repeats 2
```

## Reproduction

Use the [external training guide](../../external-training.md) to install the trainer and both agent runtimes. The simulator interpreter needs LIBERO, MuJoCo 3.9, robosuite 1.4, h5py and EGL. Make the checkout importable there. The trainer needs h5py to read the reset prefix. Set `LIBERO_DATA` to the datasets directory containing `libero_spatial`. Set `MODEL` to a local Qwen3.5-4B directory. Use free GPUs and an unused port.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export OUT="$PWD/runs/libero-train" TRAIN_GPU=0 POLICY_GPU=1
roboareal train --config configs/libero-transfer.json --max-restarts 2
roboareal verify --all "$OUT"
roboareal evaluate "$OUT" --output "$OUT-panel" --steps 0 12 24 36 \
  --seeds $(seq 16 49) --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" --port 29881
roboareal compare "$OUT-panel"
"$LIBERO_PYTHON" -m recipes.libero.branch_bench "$LIBERO_DATA" "$OUT-branch" \
  --gpus "$TRAIN_GPU" "$POLICY_GPU" --controls --chunk 10
"$LIBERO_PYTHON" -m recipes.libero.setup_bench "$LIBERO_DATA" "$OUT-setup" \
  --gpu "$POLICY_GPU" --prefetch
```

To exercise online prefetch, set `options.reset_prefetch_gpu` to a rendering device and supply an adapter with a pure `preview_reset(group)`. The default distance is the number of concurrent groups. Override it with `options.reset_prefetch_distance`. The reported training run used a shared reset cache without lookahead.

## Lost motion replies

[Fault injection results](bench/fault62/report.json) compare eight LIBERO demonstrations against uninterrupted controls. Each trial loses one reply after the simulator has executed a motion with prior gripper contact. A new process on the other rendering GPU restores the last checkpoint and replays only confirmed chunks. MuJoCo runs on CPU. Both GPUs are on the same host.

| Snapshot interval in action chunks | Replayed chunks per failure | Exact trajectories | Median total checkpoint time per trajectory | Median recovery | p95 recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 8/8 | 10.91 ms | 2.81 s | 3.66 s |
| 3 | 2 | 8/8 | 4.62 ms | 3.78 s | 4.53 s |

Exact agreement covers the full sequence of returned observations and the final state digest. Recovery includes replacement startup, restore, verification and replay. It excludes the new call that returns the missing result. Each row contains only eight samples, so the tail estimates are descriptive. This test exercises the simulator boundary using prerecorded controls. It makes no claim about agent process crashes, network partitions or a change in policy accuracy.

See [the recovery contract and reproduction command](../../simulator-recovery.md) for the snapshot format and limitations.

## Process transport and migration

[Raw counters](bench/ipc64/report.json) cover the same eight paired trajectories, 768 physical controls per transport, on a single rendering device. The order alternates by demonstration. Each protocol has one persistent process. All eight observation sequences and final state hashes matched. A separate test moved a contact state from a JSON worker to a MessagePack worker on another rendering GPU on the same host. The immediate observation, suffix result and final state matched exactly.

| Call | Calls per protocol | JSON round trip | MessagePack round trip | JSON outside method | MessagePack outside method |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset | 8 | 44.58 ms | 46.99 ms | 1.31 ms | 0.92 ms |
| Step | 39 | 294.14 ms | 292.00 ms | 1.34 ms | 0.78 ms |
| Snapshot | 16 | 1.59 ms | 0.87 ms | 1.41 ms | 0.69 ms |

Each cell is the arithmetic mean per call. Outside time subtracts the measured worker method duration from the controller round trip. It includes queueing, scheduling, encoding and pipe transfer. Snapshot request plus response size averaged 20,321 bytes with JSON and 13,463 with MessagePack. Excluding interpreter startup, calls totaled 11.85 and 11.78 seconds respectively. The step method accounts for over 99% of its latency in both runs. Shared-host noise, JPEG observation format and the small panel limit conclusions about end-to-end gains. Raw camera streams and cross-host networks need separate measurements.

See [simulator worker configuration and benchmark command](../../simulator-workers.md).
