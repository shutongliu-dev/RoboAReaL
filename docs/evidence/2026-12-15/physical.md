# What survived a physical checkpoint?

We tested **24** ManiSkill cases on one H100 host. Each case combines one of two tasks (PushCube-v1, PullCube-v1) and one of twelve reset seeds (17–24, 101–104). Physics ran on CPU, cameras used two distinct GPUs. The Panda approaches the object for 11 control steps, lowers for 10 and then moves 6 cm over five control steps. The same motion is applied to a continuously running scene and each transferred state. No policy samples are involved.

## Continuation checks

The preselected tolerance is strictly below 0.00002 for the exposed state at restore, the end-effector coordinates and the last reward after the motion. RNG, success, termination and step count must match. We also check a stronger criterion, the complete final physical-state digest. The separate image check compares the JPEG bytes.

| Reset and restore | Within tolerance | Exact final physical state | Exact final image | Median prepare time |
|---|---:|---:|---:|---:|
| Warm scene, write vector from paged state | 14/24 | 0/24 | 5/24 | 5.08 ms |
| Warm scene, replay high-level prefix | 10/24 | 6/24 | 9/24 | 87.53 ms |
| Recreate scene, write vector from paged state | 10/24 | 0/24 | 6/24 | 106.33 ms |
| Recreate scene, replay high-level prefix | 24/24 | 24/24 | 24/24 | 175.88 ms |
| Recreate scene, verified low-level control replay | 24/24 | 24/24 | 24/24 | 153.11 ms |

With fresh scenes, the plain and paged versions of vector restoration produced identical outputs to one another in **24/24**, even when they differed from the uninterrupted trajectory. In warm scenes even two replays of the same action plans agreed byte-for-byte in just **4/24**. These results isolate a simulator restoration issue, but do not identify a particular solver cache. The coarse success/terminal/elapsed check alone passed every case. Do not infer exactness from binary task rewards.

The new verified mode checks the state digest **before** the next decision. Applying the next motion also matched in this panel. Replaying low-level controls avoids repeated agent calls and intermediate rendering. It still executes all physics steps. The paired timings exclude process startup, subsequent actions and the state-store load. The high-level replay uses the normal step API including camera observations.

[Warm-scene data](bench/pages3/comparison.json) · [Reconfigured scenes](bench/pages4/comparison.json) · [Verified control replay](bench/pages5/comparison.json)

## Storage and transfer

We kept 48 decision nodes, including both steps in each prefix. Each of three trials rotated the order of the encodings. The table uses the verified replay snapshots. Bytes are logical file lengths and compressed payload bytes plus 32 bytes per newly advertised page digest. Filesystem blocks, channel headers and remote network latency are excluded.

| Content | Encoding | Stored bytes | Wire plus receipts | Median of trial p50 saves |
|---|---|---:|---:|---:|
| Physical and metadata | Plain | 3,164,025 | 781,160 | 2.50 ms |
| Physical and metadata | Whole physical blob | 2,908,041 | 781,160 | 3.27 ms |
| Physical and metadata | Paged | 430,082 | 257,342 | 2.74 ms |
| With camera history | Plain | 6,583,845 | 3,107,078 | 3.39 ms |
| With camera history | Whole physical blob | 6,327,861 | 3,107,078 | 5.16 ms |
| With camera history | Paged | 1,974,532 | 1,790,036 | 6.00 ms |

With history, pages reduced storage by 70.0% and wire bytes by 42.4% relative to plain JSON. Save latency increased. `dedup="pages"` remains opt-in. The comparison combines compression and reuse, so it cannot attribute all savings to deduplication.

## Recursive forks and migration

[Four-process results](bench/tree1/report.json) cover 24 cases and four identical continuations per case. Starting at hover, the gateway forks a child, lowers its arm, checkpoints it, forks a grandchild, and transfers the child to a fourth worker. Live parent, child, grandchild and migrated child produced matching digests over final environment, observations and stateful tool cursor. The prefix reward stayed with its owner. All environment leases closed.

The destination already held the hover checkpoint. Sending the remaining lineage took 547,669 bytes in total versus 1,954,940 bytes for self-contained paged envelopes, a **72.0%** reduction in forward payload. This excludes the pre-existing parent, control-plane inventory and transport headers. Median local inventory, packing and ingestion took 20.64 ms. These are independent simulator processes communicating through a local controller. No inter-node link was measured.

## Reproduce

Use the [state guide](../../physical-state.md) for callback and compatibility requirements. Use distinct empty output paths. Warm-scene verification can exit nonzero and writes the report before doing so.

```bash
common=(--python "$MANISKILL_PYTHON" --gpus 5 6 --seeds 17 18 19 20 21 22 23 24 101 102 103 104)
python -m recipes.rua.state_bench "${common[@]}" --output runs/fresh --fresh-scene
python -m recipes.rua.state_bench "${common[@]}" --output runs/replay --verified-replay
python -m recipes.rua.lineage_bench "${common[@]}" --output runs/lineage
python -m recipes.rua.state_bench "${common[@]}" --output runs/warm
```
