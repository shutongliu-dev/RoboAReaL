# LIBERO bowl transfer with two agents

[Configuration](../../configs/libero-transfer.json) · [Adapter](../../examples/blackbox_agent/libero_transfer.py) · [Training](../evidence/libero/lib-transfer.json) · [Checkpoint verification](../evidence/libero/verify-lib-transfer.json) · [Matched evaluation](../evidence/libero/lib-combined.json)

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

The [first panel](../evidence/libero/lib-panel.json) covers IDs 16–31. The [additional panel](../evidence/libero/lib-confirm.json) covers IDs 32–49. Results pair both agents on each of the 34 held-out IDs and bootstrap the IDs 5,000 times. The intervals describe variation among these scenes, conditional on one training run and one rollout per cell. They do not measure training-seed uncertainty or correct for checkpoint selection. v24 is the highest observed score. v36 is the planned endpoint. The Qwen Code process reached its turn limit on 31–33 of 34 attempts per checkpoint. Its final simulator state determines the outcome.

Across 180 training episodes, the agents executed 11,472 post-reset control steps. A total of 926 calls were retained at collection and 353 post-terminal calls were excluded. Training used 568 calls with 43,388 supervised response tokens, zero supervised context positions and 2,514 image references with 2,184 processor cache hits. The observed 2,223.87 s includes interruption time and excludes startup and separate evaluation. Median episode latency was 14.64 s, p95 was 28.57 s and p99 was 75.10 s. An extra telemetry process survived the interruption for part of this run, so device sample counts and utilization means should not be used for scaling claims.

### Independent training repeat

[Training](../evidence/libero/librep.json) | [36 verified checkpoints](../evidence/libero/verify-librep.json) | [Held-out counts](../evidence/libero/evaluation.json) | [Paired statistics](../evidence/libero/librep-panel.json)

We repeated the recipe with `training.seed=2027` and fresh output and initial adapter directories. The configurations match after removing those paths and the seed. The second run completed 62 groups (186 episodes) and 36 optimizer updates without a restart. The two panels have the same task hash, including the agent and initial scene in each case.

| Update | URA | Qwen Code | Total | Gained / lost vs own v0 | Change in success, paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 25/34 | 16/34 | 41/68 | 0 / 0 | reference |
| 12 | 22/34 | 17/34 | 39/68 | 12 / 14 | -2.9 pp [-20.6, 14.7] |
| 24 | 27/34 | 20/34 | 47/68 | 14 / 8 | +8.8 pp [-4.4, 23.5] |
| 36 | 26/34 | 16/34 | 42/68 | 15 / 14 | +1.5 pp [-16.2, 19.1] |

Both adapters started with all 12 LoRA B matrices equal to zero. The initial parameter digests differ because the A matrices are initialized separately. Evaluation inherited the provider seed configuration and ran concurrent agents without a shared per-request seed schedule. The original panel was split across separate processes, while the repeat evaluated all four checkpoints in one process. Even the initial policies differed by nine observed successes. We cannot attribute that gap to training. The second run reached the same final count, but it did not reproduce the first run's gain. Neither the observed peaks nor the timing difference establish an improvement in time to accuracy.

## Reproduction

Set up the [trainer](../guides/standalone.md), [agent clients](../../examples/blackbox_agent/README.md) and [LIBERO simulator](../simulation/simulation-execution.md#prepare-a-new-simulator-interpreter). Make the checkout importable in the simulator environment. The trainer needs h5py to read the reset prefix. Set `LIBERO_DATA` to the datasets directory containing `libero_spatial`. Set `MODEL` to a local Qwen3.5-4B directory. Use free GPUs and an unused port.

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
