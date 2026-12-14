# RoboAReaL runtime study · 2026-12-14

The system under test manages physical state, schedules heterogeneous work, and runs distributed rollouts. The experiments hold the reward and optimization rules fixed. Sampling is a separate [strategy](../roboareal/sampling.py). The default chooses tasks uniformly, then chooses uniformly among their registered decision states. Set `sampling_strategy` to `learning` or `package.module:factory` to opt in to a different proposal and group budget. Existing adaptive configuration files select the learning plugin.

## What runs where

1. **Physical state virtualization.** Persistent subprocesses own native simulator objects. A checkpoint binds the simulator contract, physical state, RNGs, tool state and agent context. [StateStore](../roboareal/states.py) restores fresh copies, supports recursive parents and checks content hashes. Export includes missing ancestors. For stores with `dedup=True`, distinct agent contexts can reference one physical blob. The RAM cache is byte bounded. A single owner can call `collect(retain)` at a quiescent boundary to preserve roots, pins and their ancestors and sweep unreachable files. Concurrent distributed GC is unsupported.
2. **Physical-aware execution scheduling.** [Lookahead](../roboareal/preparation.py) prepares fixtures while active groups lease workers. A demanded fixture can bypass the prefetch queue. The [DAG](../roboareal/execution.py) grants all resources for a node together, including GPU-local render slots. Inference, VLA, tool programs, planning and physical execution have separate resource limits within the graph. The router uses outstanding calls, recent latency and tail estimates. vLLM handles continuous batching. A version can be served only after its immutable binding has been registered. The group limit and policy lag jointly bound admission.
3. **Elastic distributed rollout runtime.** [ElasticFleet](../roboareal/elastic.py) admits, drains and replaces workers. Its queue-based reconciler respects a capacity limit and preserves leased slots. The MuJoCo burst test drives this controller. The training recipe keeps a fixed number of warm workers and replaces failed simulator processes. Replay is limited to confirmed simulation boundaries. Real robot actions are outside this retry contract. [Parallel launch](../roboareal/inference/services.py) keeps one owner thread per service until shutdown. All replicas must become ready before training starts.

Identical first observations can share a render for restored decisions under the same renderer contract. Shared mutable RGB slots, pose mode, later views and sampled responses bypass that cache. vLLM processor hits reference immutable visual tensors stored once per run. Training uses copy-on-write memory maps. The current exact recorder accepts one image per cached request. Local VLA RGB exchange supports shared memory. The measured Qwen recipe still sends JPEG over HTTP and uses MessagePack on simulator pipes. No end-to-end zero-copy claim is implied.

## Qwen3.5-9B and ManiSkill scaling

[Measurements](evidence/runtime-20261214/systems.json) include trial-level timings, endpoint call counts, GPU readings, training masks and version lag. A single shared H100 server ran CPU physics and GPU rendering on six selected devices with 16 warm simulator workers. One or two Qwen3.5-9B vLLM endpoints served the initial zero-delta adapter. Both were loaded throughout the sweep. The one-endpoint condition sent all calls to the first GPU. This measures routing scalability with the second model still resident.

Each point has two trials, first in ascending and then descending order. Each trial ran 32 continuations, four per decision state, on PushCube and PullCube from hover or contact-ready states. Every episode made two visual calls. Actions and success labels matched on all 512 measured episodes across the 16 trials. This short deterministic test isolates system behavior. It does not measure long-horizon agent quality.

| Concurrent episodes | Episodes/s, 1 endpoint | Episodes/s, 2 endpoints | 2 / 1 | Mean trial p95, 1 / 2 (s) | Mean device utilization, 1 / 2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.99 | 1.50 | 1.52× | 1.76 / 1.10 | 71% / 39% |
| 4 | 3.77 | 4.60 | 1.22× | 2.14 / 1.35 | 64% / 54% |
| 8 | 5.46 | 11.16 | 2.04× | 2.06 / 0.91 | 74% / 38% |
| 16 | 9.30 | 10.37 | 1.11× | 2.30 / 2.07 | 51% / 41% |

Rates divide total episodes by total wall time across both trials. Latency starts at branch admission and excludes the outer concurrency gate. GPU readings sample whole devices every 500 ms and include unrelated workloads. The 8-way speedup above 2× is sensitive to noise. Single-endpoint trials there varied from 4.17 to 7.89 episodes/s. At 16 concurrent episodes, two-endpoint scaling efficiency was 55.7%. For this workload, start at eight and remeasure after changing the model or hardware.

**Fault injection.** After a reference episode, the benchmark terminated its own simulator process and forced the same branch onto that slot. The replacement PID restored the decision and finished in 19.11 s including startup and replay. It matched image hashes, tool choices, simulator step count, state key and success. The simulator channels sent 8,666,758 bytes and received 30,337,048 bytes across setup, warmup, trials and failover. These counters exclude model HTTP traffic.

## Training and idle time

The training window starts when the first group is admitted and ends at the last publication or group completion, whichever comes later. The wider job window runs from the startup journal timestamp to creation of the final result file on the original host. It includes service loading, evaluation and service teardown. It excludes torchrun bootstrap before the journal. All jobs used the same initial adapter, 8 updates, lag limit 2, training seeds 17 and 18, and held-out seeds 101 and 102. A single H100 trained LoRA with AReaL. Four GPUs hosted renderers, including the training and policy devices.

| Run | Setup to admission (s) | 8 updates (s) | Updates 2–8 (s) | Job window (s) | Episodes/h | Trace MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed1 | 85.5 | 150.0 | 66.4 | 252.2 | 864 | 92.3 |
| runtime1 | 66.7 | 82.5 | 42.6 | 175.3 | 1570 | 27.9 |
| dual1 | 126.8 | 63.2 | 30.3 | 221.5 | 2051 | 27.1 |
| fixed2 | 85.9 | 101.7 | 56.8 | 224.9 | 1275 | 92.3 |
| dual2 | 95.6 | 94.9 | 61.6 | 207.1 | 1365 | 27.1 |

- `fixed1` and `fixed2` bracket the first two optimized runs. They use one active group, JSON simulator RPC and one policy server. Their different times show substantial host variability.
- `runtime1` combines lookahead, up to four active groups, binary transport, restored-view reuse and vLLM processor caching. It used the same uniform proposals as the fixed baseline. Compared with the faster fixed run, time for eight updates fell by 18.8%. This is a combined configuration comparison. It cannot isolate a single optimization.
- `dual1` adds a second policy server on a device that already hosts a renderer. It served 18 and 99 calls on the two endpoints. Service startup was sequential. In `dual2`, services launch concurrently and training waits for both bindings. The code was developed between runs. Only the baseline was repeated without an intentional configuration change. Host contention and cache state varied.

The parallel launch reduced setup-to-admission from 126.8 s to 95.6 s. The training window grew from 63.2 s to 94.9 s. Only 2 of 117 requests went to the initially slow endpoint on that run. The router could keep a stale latency estimate indefinitely. After the sweep, a regression test and a load-triggered recheck were added. After 15 s idle, an eligible replica can serve one real request when another endpoint is busy. Successful rechecks refresh the latency history. This change has a controlled timing test only. Pass `probe_after_s=None` to `ReplicaPool` to disable it for the earlier routing behavior.

The single-server runtime eliminated 31 of 36 first renders through 27 cache hits and four coalesced requests. Only 35 unique persisted visual features were needed for 117 traces including evaluation. All visual calls still sampled or decoded their own responses. The 26.98 s of measured rollout and optimizer overlap included only 0.25 s when preparation was also active. This small four-fixture bank demonstrates a three-stage overlap interval. Sustained overlap on larger banks needs further measurement.

All five jobs reached eight commits. The audit checked every recorded training call against its group alias, revision and weight digest prefix, with maximum lag two. Context tokens contributed zero loss. Evaluation remained 4/8 at updates 0, 4 and 8. These runs provide no time-to-accuracy or cost-to-accuracy result for the 75% threshold. Measured device utilization includes other tenants. Drawing a cost conclusion requires isolated GPU accounting.

## Physical migration and transport

[MuJoCo results](evidence/runtime-20261214/migration.json) use matched MuJoCo 3.9.0 CPU installations on Windows and Linux. A two-link arm moved a sliding block by 2.20 cm. The controller moved the integration state from Windows to Linux and back. Maximum state errors after identical continuations were 1.49e-13 and 1.24e-14, respectively. An injected process death after five extra physical steps led to a fresh process restoring the last confirmed state in 0.45 s including replay, with zero final error.

| Remote processes | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Continuations/s | 10.88 | 21.49 | 39.71 | 72.11 |
| Efficiency relative to 1 | 100% | 98.8% | 91.3% | 82.9% |

Each point includes two passes with 12 continuations per process per pass. All measured remote simulators ran on the same Linux host. Sending 160 predetermined controls at once was 8.88× faster than 16 calls of 10 steps each. This optimization applies only up to the next observation-dependent decision. In a separate burst, queues of 0, 2, 8, 16, 2 and 0 continuations produced 0, 2, 8, 8, 2 and 0 remote processes. Launch latency reached the first request because subprocess creation precedes readiness. Keep a warm minimum for latency-sensitive workloads.

[Codec timings](evidence/runtime-20261214/codec.json) use 16 real ManiSkill snapshots, 100 passes and a canonical round-trip check. Median per-frame encode plus decode was 506 µs with Python JSON, 178 µs with Rust-backed orjson and 150 µs with native MessagePack. Mean payload sizes were 37,837, 35,189 and 20,396 bytes. The runtime uses the existing native MessagePack codec. Writing a custom Rust or C++ implementation has low priority at these service times. The benchmark excludes network latency and simulator execution.

## Reproduce

Provision [training dependencies](standalone.md) and install msgpack in the controller and worker environments. Use distinct, available GPUs and fresh output directories. Example device numbers assume the topology of this study. The runs below should execute sequentially.

```bash
export TRAIN_GPU=4 POLICY_GPU=1
common=(--steps 8 --max-groups 48 --max-lag 2 --render-gpus 4 3 1 7 --profile-gpu --memory-fraction .34)
OUT=runs/fixed1 VARIANT=fixed bash recipes/rua/train.sh "${common[@]}"
OUT=runs/runtime1 VARIANT=runtime bash recipes/rua/train.sh "${common[@]}"
python -m recipes.rua.throughput --run runs/fixed1 --output runs/scale1 \
  --policy-gpus 3 4 --render-gpus 0 1 3 4 5 7 --workers 16 --levels 1 4 8 16 --episodes 32 --repeat 2
OUT=runs/dual1 VARIANT=runtime bash recipes/rua/train.sh "${common[@]}" --replica-gpus 3
OUT=runs/fixed2 VARIANT=fixed bash recipes/rua/train.sh "${common[@]}"
OUT=runs/dual2 VARIANT=runtime bash recipes/rua/train.sh "${common[@]}" --replica-gpus 3 --parallel-replicas
python -m recipes.rua.systems_report --scale runs/scale1 --devices 3 4 --visual \
  --train runs/fixed1 runs/runtime1 runs/dual1 runs/fixed2 runs/dual2 > runs/systems.json
python -m recipes.rua.systems_view runs/systems.json runs/systems.html
python -m roboareal.timeline runs/dual2
python -m recipes.rua.wire_bench runs/fixed1/decision-runs/*/states
```

For migration, install matching MuJoCo, NumPy and msgpack in each worker environment. Create a local JSON list with one controller-side simulator followed by remote placements. Repeat the remote entry eight times to exercise the full sweep. Each remote placement uses a preconfigured SSH host alias and the same source revision.

```json
[
  {"python": "/local/bin/python", "root": "/local/RoboAReaL"},
  {"host": "sim-host", "python": "/remote/bin/python", "root": "/remote/RoboAReaL"}
]
```

```bash
python -m recipes.rua.migrate --placements placements.json --output runs/migration --burst
```

This study used one actor rank. A [follow-up study](pipeline-scaling.md) exercised two and four training ranks on one host. Cross-host tests cover CPU simulator migration and remote process management. Multi-host GPU inference and training, recovery after controller failure during publication and RUAInfer compatibility need separate validation. The full Uni-Robot-Agent and VLA recipe has [separate measurements](rua-gpu.md).
