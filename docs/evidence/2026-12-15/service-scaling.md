# Physical state transfer and VLA service scaling

All measurements used a shared eight-H100 host. The policy-service tests below exclude LLM reasoning and optimizer steps. An episode ends at the simulator's success or step limit. Each throughput denominator is the measured trial wall time after warmup. The last section identifies which training runs actually invoked the service.

## How much state crosses the worker boundary?

The [lineage test](bench/tree2/report.json) used four independent ManiSkill processes and two rendering GPUs. PushCube and PullCube each ran with seeds 17 through 24 and 101 through 104. For all 24 cases, four suffixes produced the same digest over environment, view and tool state. The test also checks that children cannot claim the root reward. The second migration transferred 547,621 bytes in aggregate when the destination advertised its cached pages. Sending each complete snapshot would require 1,954,929 bytes. The 72.0% reduction excludes initial seeding of the cache. Median local transfer took 20.45 ms. There is no cross-host measurement.

```bash
python -m recipes.rua.lineage_bench --python "$MANISKILL_PYTHON" \
  --gpus 0 1 --seeds 17 18 19 20 21 22 23 24 101 102 103 104 --output runs/lineage
```

## OpenPI policy requests

[One item](bench/pi1a/report.json) and [four items](bench/pi4a/report.json) compare an OpenPI policy in a separate interpreter using shared image references or inline images. The width-four microbenchmark measured 13.15 chunks/s from four sequential singleton calls, 22.21 chunks/s with inline batching and 29.38 chunks/s with shared images and batching. These figures cover warmed requests. The measured request payloads for a batch were 4,195,400 bytes inline and 1,428 bytes with references, excluding the referenced pixels themselves.

Batch shape affected the numerical result. At width four the maximum absolute action difference was 0.05258. [The first physical check](bench/vla-closed1/report.json) had 16 cases per trial. [The 32-case check](bench/vla-closed2/report.json) produced 12 or 13 successes depending on the trial. A count alone cannot establish that two executions are equivalent.

### Holding the physical execution fixed

In the [fixed-shape sweep](bench/vla-padded/report.json), the service pads every physical batch to four, including the one-request control. All six trials had identical initial observation hashes, initial joint positions, command and RGB hash sequences, step counts and outcomes across the 32 tasks. Each trial finished 12/32 with 1,096 environment steps. The timing window was 5 ms.

| Dispatch | First trial (s) | Second trial (s) |
| --- | ---: | ---: |
| Single request, padded to four | 17.01 | 16.87 |
| Up to four, timer only | 16.86 | 16.64 |
| Up to four, fill when a replica becomes ready | 8.43 | 8.36 |

The last mode coalesces queued work again as the resource becomes available. Its median elapsed time was about half the padded single-request control. Padding is deliberately expensive, so this ratio applies only to the same physical batch shape. The unpadded singleton trials took 9.78 and 10.08 s.

### Replicas and load

Each cell reports the median of three warmed, fixed-shape trials. The latency column is the median of the per-trial p95 VLA call latencies, including queue time. Matched cells at each load have identical per-case command and RGB hash sequences, lengths and outcomes.

| Workers | Episodes per trial | Policy replicas | Episodes/s | p95 VLA (ms) | Success |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 32 | [1](bench/vla-1control/report.json) | 3.46 | 350 | 12/32 |
| 8 | 32 | [2](bench/vla-2strong/report.json) | 4.20 | 255 | 12/32 |
| 16 | 64 | [1](bench/vla-1loaded/report.json) | 5.14 | 644 | 28/64 |
| 16 | 64 | [2](bench/vla-2weak/report.json) | 6.98 | 340 | 28/64 |

A second replica improved throughput by 21.4% at eight workers and 35.6% at sixteen. Dividing each speedup by two gives 60.7% and 67.8% replica scaling efficiency. Doubling the load, workers and replicas together increased throughput by 2.01 times. The one-replica result already improves with more workers. The joint gain cannot be attributed to the second GPU alone. [Small control](bench/vla-1control/utilization.json), [large control](bench/vla-1loaded/utilization.json) and [two-replica](bench/vla-2weak/utilization.json) utilization samples cover whole devices and may include other users.

### Reproduction

Use compatible OpenPI code and a policy checkpoint for the ManiSkill tasks. Configure the three paths in the commands for your installation. Weights are external. Use fresh output paths and set `--render` to the GPUs used by your simulator workers.

```bash
python -m recipes.rua.pi05_bench runs/pi4 --sim "$MANISKILL_PYTHON" \
  --source "$OPENPI_SOURCE" --python "$OPENPI_PYTHON" --checkpoint "$OPENPI_CHECKPOINT" \
  --gpu 0 --width 4 --repeats 24
python -m recipes.rua.pi05_rollout runs/padded --sim "$MANISKILL_PYTHON" \
  --source "$OPENPI_SOURCE" --python "$OPENPI_PYTHON" --checkpoint "$OPENPI_CHECKPOINT" \
  --gpus 0 --render 0 --workers 8 --episodes 32 --width 4 --window-ms 5 \
  --fixed-shape --order 1 4 4 4 4 1 --timer-only 0 1 4 5
```

For the replica sweep use `--order 4 4 4` without `--timer-only`. Select one or two policy devices with `--gpus`, then repeat with 16 workers and 64 episodes.

## Was the policy called during agent training?

The [external VLA recipe](../../../configs/external-vla.json) completed [8 updates and 33 episodes](evidence/agent-pi.json) with two agent implementations. The [resource profile](bench/agent-pi/resource-profile.json) recorded only two OpenPI requests, each a singleton. [All eight checkpoints verified](evidence/verify-agent-pi.json). This establishes that the agent can invoke the service during training. The sample is too sparse to show an end-to-end training gain from VLA batching.
