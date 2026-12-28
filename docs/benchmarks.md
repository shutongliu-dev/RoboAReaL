# Benchmarks

These experiments ran on shared H100 hardware. Each measures a different part of the system. Use your own runs for comparisons. The [original measurements](https://github.com/shutongliu-dev/RoboAReaL/tree/d68932ea2e5e67db4ed848a736ebd4cb81c394d8/docs/evidence) are available in Git history.

## LIBERO replay

The bowl transfer workload contains two traces of 60 and 62 groups, each with three episodes. We ran each twice in opposite order for 732 replays per variant. We divided total episodes by total timed seconds, excluding startup and warmup. CPU physics, H100 EGL rendering, tool calls and state transport were timed. No model or optimizer ran.

| Variant | Seconds | Episodes/s | Relative throughput |
| --- | ---: | ---: | ---: |
| Reference | 473.33 | 1.55 | 1.00× |
| Fused Panda controller | 142.05 | 5.15 | 3.33× |
| Integrated | 143.70 | 5.09 | 3.29× |

All variants matched the reference on decision observations, final physical states and outcomes on this host. Recheck equivalence when changing the assets, simulator or controller. [Replay your run](simulation.md#libero-replay) with `--layout recorded`. Compare totals in `summary.json`.

## ManiSkill

With Qwen3.5-9B on PushCube and PullCube, routing eight concurrent episodes to two loaded policy replicas raised throughput from 5.46 to 11.16 episodes/s (2.04×) compared with routing to one. The test used 16 warm simulator workers.

For eight LoRA updates, the fixed setup took 150.03 and 101.67 seconds. Lookahead, up to four concurrent groups, binary transport and caching together took 82.54 seconds, 18.8% less than the faster baseline. Timing starts at first group admission and ends after the last publication or group completion. It excludes startup and final evaluation. The spread between baselines limits what a single optimized run can establish.

With the [training environment](training.md#runtime-environments), compare `VARIANT=fixed` and `VARIANT=runtime` in [train.sh](../recipes/rua/train.sh) using the same devices, seeds and update budget. Use [throughput.py](../recipes/rua/throughput.py) to vary replica count separately.

## Held-out success

Two local Qwen3.5-4B LoRA runs trained on LIBERO demonstrations 0–15. Each evaluation used 34 other demonstrations (16–49) with both Qwen Code and Uni-Robot-Agent. The policy continues a bowl transfer partway through the demonstration. This measures one task from a prepared state.

| Training run | Initial | Update 12 | Update 24 | Update 36 |
| --- | ---: | ---: | ---: | ---: |
| First | 32/68 | 40/68 | 46/68 | 42/68 |
| Second | 41/68 | 39/68 | 47/68 | 42/68 |

The final improvement varied from 1 to 10 cases. Repeat with multiple seeds before attributing small differences to learning.

Set up [local training](training.md#local-training) and the [LIBERO worker](simulation.md#libero-replay). Set `MODEL` to Qwen3.5-4B and install h5py in the trainer. Use free GPUs and ports.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export OUT="$PWD/runs/libero-train" TRAIN_GPU=0 POLICY_GPU=1
roboareal train --config configs/libero-transfer.json --max-restarts 2
roboareal verify --all "$OUT"
roboareal evaluate "$OUT" --output "$OUT-panel" --steps 0 12 24 36 \
  --seeds $(seq 16 49) --policy-gpu "$POLICY_GPU" --render-gpus "$POLICY_GPU" --port 29881
roboareal compare "$OUT-panel"
```

## Native AReaL

Qwen3.5-4B LoRA training and SGLang inference shared one H100 80 GB. Integrated sampled 147 episodes in 49 groups. The learner used 24 groups with varied rewards (72 episodes) over three updates with zero policy lag.

Two restart tests restored update 1 and completed update 3. Omitting frozen parameters reduced the final distributed checkpoint payload from 10.36 GB to 5.63 MB. Median save time across three saves per run fell from 28.05 to 7.68 seconds. Recovery requires the original base model.

[Run a paired study](training.md#native-areal) to compare time to a held-out score. Multi-GPU scaling and training speedup at equal success remain unmeasured.
