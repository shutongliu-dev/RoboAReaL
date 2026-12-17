# RL execution in LIBERO

[Run guide](../../simulation-execution.md) · [Recorded commands](../2026-12-15/bench/transition65/choices.json) · [Two-pass results](execution/controlled.json) · [Offline checks](verify.py)

The combined configuration processed **1.243 episodes/s** on a CPU host with software EGL, compared with **0.482 episodes/s** for the reference. All 12 passes produced the same 180 episode records and 105 successes. The policy commands came from an earlier [Qwen3.5-4B LoRA run](../2026-12-15/libero.md). Replay excludes inference, agent subprocesses, optimization, weight publication and evaluation. No GPU or remote connection was used.

## Same work, different execution paths

Each timed pass replays 60 groups of three attempts. Every configuration uses the same 16 starting scenes, 636 commands and 11,472 task controls. Each attempt starts by applying a demonstration prefix up to a fixed offset after gripper closure. The 16 cold prefixes take another 869 controls. The original logs omit tool boundaries, so we issue one tool call per command. This gives 816 observation points including the initial observations.

| Arm | Pass 1 (s) | Pass 2 (s) | Group p95 (s) | Episodes/s | Relative rate | Task controls run per pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference` | 433.78 | 313.50 | 9.48 | 0.482 | 1.00× | 11,472 |
| `whole` | 448.92 | 328.25 | 12.56 | 0.463 | 0.96× | 4,920 |
| `physics` | 310.25 | 219.89 | 7.48 | 0.679 | 1.41× | 11,472 |
| `reuse` | 229.72 | 195.80 | 8.72 | 0.846 | 1.76× | 4,044 |
| `combined` | 161.10 | 128.53 | 5.63 | 1.243 | 2.58× | 4,044 |
| `scheduled` | 149.45 | 149.12 | 6.16 | 1.206 | 2.50× | 4,044 |

We divide total episodes by total group wall time across both passes. The p95 pools 120 group times per configuration. The first pass runs in table order and the second in reverse order. Every pass starts fresh workers, a 16 MiB reset cache and, if enabled, a 16 MiB transition cache. Workers warm up with one reset and a control before timing. Each group includes setup, tool execution, scheduled work, camera encoding, IPC and verification. Imports, process creation, warm-up and shutdown are outside the interval. In the scheduled configuration, three physics workers share one extra render process. Per-stage instrumentation is off.

Each configuration is checked episode by episode against the first reference pass. The sequence digest covers both camera JPEGs, robot state, rewards, success and termination at every visible decision. The final physical digest covers the integration vector, controller and gripper memory, random state, fixtures, contacts and clock. The asset and model contract is checked separately, excluding the declared execution selection. This compares decisions and the final state. Intermediate floating-point values inside each physics tick can differ without being detected by this test.

The combined arm skipped 7,428 task controls (64.75%) by restoring their exact results. The physics arm ran every control, giving an independent 1.41× measurement of the smaller simulation loop. Whole-command reuse alone saved controls but took longer in both passes. Each hit still requires state transfer, restore, verification and fresh rendering in that arm.

The combined arm reached 2.69× the reference rate in the first pass and 2.44× in the second. The ordering of local and scheduled cameras reversed between passes. Use local cameras as the starting point. Compare the separate renderer when physics worker memory is a constraint. The shared host had variable load, including low-priority builds during development. Two passes provide limited evidence about small differences between camera placements.

The two-pass measurements were collected during development, before the final split of worker state, replay and reporting into separate modules. After that refactor we checked the bundled run against the original reference using all 180 episode records. The mixed program study measures work counts while regression tests ran on the same host. Its wall times are excluded from the speed comparison.

## Where the work went

[Reference profile](execution/reference-profile.json) · [Combined profile](execution/combined-profile.json) · [Bundled reads](execution/bundled-profile.json)

The independent diagnostic passes below enable stage counters. The first combined profile used a 64 MiB transition budget, of which 9,510,030 bytes were occupied, with no eviction. This informed the 16 MiB setting used in the two-pass study. These timing samples are excluded from the table above.

| Work in one 180-episode pass | Reference | Combined |
| --- | ---: | ---: |
| Task controls actually executed | 11,472 | 4,044 |
| Prefix controls executed | 869 | 869 |
| Physics substeps including prefixes | 308,525 | 122,825 |
| OSC feedback calls | 308,525 | 122,825 |
| robosuite observable updates inside step requests | 308,525 | 0 |
| Explicit wrapper forward calls inside step requests | 617,686 | 260 |
| Single-camera renders across all requests | 1,696 | 520 |

The 392 command hits include 81 terminal results. Restored commands reuse 392 image pairs and shared resets reuse another 164. The remaining feedback rate stays at 25 updates per control. The forward counter counts calls to the wrapper's `sim.forward` method. It excludes the individual engine components called directly in C++. The counters for step requests exclude reset and restore work.

## Transport cost

Saving repeated motion increases the number of state reads. The `bundled` arm includes a fresh snapshot with each mutation and a non-image observation with each restore. This eliminated 1,632 separate snapshot requests and 556 state requests. The 16 full observations after cold resets still go over the wire.

| Profile | RPCs | Sent bytes | Received bytes | Total bytes |
| --- | ---: | ---: | ---: | ---: |
| Reference | 1,208 | 3,072,390 | 18,637,512 | 21,709,902 |
| Combined | 3,036 | 7,989,183 | 27,791,922 | 35,781,105 |
| Combined with bundled reads | 848 | 7,904,263 | 16,607,542 | 24,511,805 |

Bundling cut message round trips by 72.1% and bytes by 31.5% relative to combined. Both caches held 9,510,030 bytes and evicted no entries. All counters cover local MessagePack traffic after warm-up, including enabled profiling fields. These measurements do not include SSH framing, encryption or network latency.

## When a program contains two commands

[Short camera probe](execution/pairs.json) · [Mixed program probe](execution/mixed.json)

The two program layouts here are synthetic. Neither describes the original agents' actual tool boundaries. In the first two groups, pairing adjacent commands leaves 19 visible observations across six episodes. Rendering each command and reset costs 66 camera calls. Requesting only the visible images costs 38, and the combined configuration costs 16. The independent renderer also produces 16 identical camera images. Its scheduler saw three two-request batches and eight singletons, including warm-up. Each renderer still draws one snapshot at a time.

The full mixed workload keeps the same 636 commands and places them in 302 single-command and 167 two-command programs. This leaves 649 visible observations, including 180 episode starts. All 180 final physical states agree with the single-command layout. The number of decisions changed for 134 episodes, so we compare observation digests only within each layout.

The same control matrix sometimes occurs inside one program and at the end of another. A cache with separate entries for the two observation types recomputed 1,015 controls. Sharing the physical successor across views avoided that work (20.1% of the combined arm's 5,059 controls). The projected arm recorded 136 cross-view hits and needed to fill 18 missing image pairs. On this workload, cross-view sharing saved physics while leaving total camera work unchanged.

| Mixed workload | Executed task controls | Single-camera renders | RPCs | Total wire bytes |
| --- | ---: | ---: | ---: | ---: |
| Reference | 11,472 | 1,696 | 1,208 | 21,710,430 |
| Combined | 5,059 | 444 | 2,988 | 34,471,859 |
| Combined with cross-view sharing | 4,044 | 444 | 3,054 | 35,094,717 |
| Cross-view sharing, bundled reads and native actuation | 4,044 | 444 | 863 | 23,867,831 |

All four paths returned identical episode records for this layout, with 105 successes. The last arm used the original Python OSC, applied torques and finger commands in C++, and bundled 2,188 reads. It needed 15 image fills. For concurrent requests, the producer that reaches the cache first determines whether the initial entry has images. This can change the number of cross-view hits or fills without changing the agent-visible results.

## Paired headless simulation

[Spatial](execution/dynamics.json) · [Stripped assets](execution/stripped.json) · [Native actuation](execution/actuation.json) · [Goal](execution/goal.json)

The dynamics test uses three Spatial bowl transfers and three Goal tasks (placing a bowl, pushing a plate and opening a drawer). For each suite we take demonstrations 0–7 of each task. We alternate which configuration goes first. Controls are sent in blocks of at most ten, with a cut inside a grasp for Spatial and at the midpoint for Goal. The comparison includes every returned non-image observation and the complete physical state at the cut and at completion. Spatial cases require gripper contact before or at the cut. A push or slide can succeed without a closed grasp.

| Suite and candidate | Exact pairs | Successes on each path | Controls per path | Reference controls/s | Candidate controls/s | Relative rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial · rigid loop | 24/24 | 24/24 | 2,444 | 24.03 | 58.65 | 2.44× |
| Spatial · rigid loop, stripped visual assets, profiling on | 24/24 | 24/24 | 2,444 | 24.79 | 66.75 | 2.69× |
| Spatial · rigid loop and native actuation | 24/24 | 24/24 | 2,444 | 35.52 | 103.35 | 2.91× |
| Goal · rigid loop and native actuation | 24/24 | 21/24 | 2,760 | 42.39 | 131.70 | 3.11× |

The three unsuccessful Goal cases exhausted their demonstrations on both paths without triggering success. They are bowl demo 0, plate demo 1 and drawer demo 6. The four rows were measured in separate sessions. Reference throughput varied between sessions, so the differences between rows cannot isolate the incremental benefit of moving actuation into C++.

The timer covers step requests including IPC. It excludes reset, reading the source demonstrations, explicit checkpoint requests, startup and rendering. The controller still checks success after each individual control and stops at the first terminal result.

Removing visual-only data is a separate instrumented Spatial experiment. All 271 geom slots remain. Mesh count drops from 79 to 12 and texture data drops from 188,804,955 bytes to zero. The compiled model buffer reported by `mjModel.nbuffer` drops from 268,606,564 to 3,283,172 bytes. Linux peak resident size **through the end of physics worker construction** was 1,213–1,227 MB with the original assets and 325–327 MB with stripped assets (decimal MB). This is a per-process startup measurement. The dedicated renderer still loads full assets, and training processes require additional memory.

### A controller change that failed the equivalence check

With the [experimental Eigen OSC](execution/experimental-osc.json), the original and new controllers both succeeded on Spatial demo 0 of all three tasks. The control counts matched (92, 113 and 118). **None of the three paired trajectories matched exactly.** The returned observation sequence, physical state at the grasp and final physical state differed in every case. This is why the recommended configuration keeps the Python OSC and only offers the Eigen implementation with explicit permission for numerical changes. The separate native actuation option above still uses the original OSC.

To reproduce that failure, build with `--osc` and Eigen3 headers. Pass the `settings.candidate` object from the experimental report as `--execution` to `dynamics_bench` with `--demos 0 --chunk 10`. The benchmark writes the report before exiting with a nonzero status on any difference.

## Reproduction

The host exposed Intel Xeon Platinum 8573C CPUs with a four-core quota and 16 GiB memory. We used Python 3.12, NumPy 1.26.4, MuJoCo 3.9.0, robosuite 1.4.1, Pillow 13.0.0, [LIBERO at 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) and [official demonstrations at f13aa24](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a). The software renderer and BLAS libraries were limited to one thread. The six demonstration filenames are the [registered task paths](../../../recipes/libero/worker.py) followed by `_demo.hdf5`.

Use the [worker setup](../../simulation-execution.md#prepare-a-new-simulator-interpreter) and compile the extension in that interpreter. To check the saved artifacts without simulator dependencies, run the first command below from the checkout. In the paired and mixed program JSON files all compared arms share the reference's exact row list. Each arm retains the digest and mismatch list. The two-pass summary records the digest for each complete pass. A new run will also save per-episode rows under each arm.

```bash
python -S docs/evidence/2026-12-17/verify.py
mkdir -p runs
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/controlled \
  --data "$LIBERO_DATA" --gpus 0 --repeats 2 \
  --arms reference whole physics reuse combined scheduled
python -S docs/evidence/2026-12-17/verify.py --write-mixed runs/mixed-commands.json
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/mixed \
  --source runs/mixed-commands.json --layout recorded --profile \
  --data "$LIBERO_DATA" --gpus 0 --repeats 1 --arms reference combined projected
```

To reproduce the diagnostics, use the same interpreter and the experiment settings kept with each result. The earlier combined profile has a larger cache budget. The example below uses the current 16 MiB setting for both optimized arms.

```bash
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/profiles \
  --data "$LIBERO_DATA" --gpus 0 --repeats 1 --profile \
  --arms reference combined bundled
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/pairs \
  --data "$LIBERO_DATA" --gpus 0 --repeats 1 --profile \
  --groups 2 --layout pairs --arms reference views scheduled combined python

results=docs/evidence/2026-12-17/execution
integrated=$("$LIBERO_PYTHON" -c 'import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["integrated"]["execution"]))' "$results/mixed.json")
"$LIBERO_PYTHON" -m recipes.libero.execution_bench \
  runs/mixed-commands.json "$LIBERO_DATA" runs/integrated \
  --layout recorded --gpus 0 --execution "$integrated" \
  --transition-bytes 16777216 --reset-images --terminal --images --share-views \
  --reference runs/mixed/r0-reference/report.json

for test in dynamics stripped actuation goal; do
  suite=spatial
  if [ "$test" = goal ]; then suite=goal; fi
  settings=$("$LIBERO_PYTHON" -c 'import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["settings"]["candidate"]))' "$results/$test.json")
  "$LIBERO_PYTHON" -m recipes.libero.dynamics_bench "$LIBERO_DATA" "runs/$test" \
    --execution "$settings" --suite "$suite" --chunk 10
done
```

For a GPU deployment repeat the comparison on the target renderer and compare training with matched seeds. Track trained tokens per second, updates per hour, policy lag and paired held-out scores at equal update budgets. A faster simulator can leave inference, scheduling or training as the dominant cost.
