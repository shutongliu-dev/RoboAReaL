# LIBERO execution on a shared H100 host

**The fused arm processed 732 recorded episodes in 142.05 seconds. The stock arm took 473.33 seconds.** This gives 3.33× the replay throughput on the same host with NVIDIA EGL. It measures simulator work, tool calls and state transport. The agents and optimizer were offline. [Historical timing](#training-overlap) shows why the training speedup needs a separate experiment.

## Inputs and comparison

The [first training run](execution/choices-60.json) contributed 60 groups of three episodes. A [second run](execution/choices-62.json) contributed another 62 groups. Both used the tabletop bowl transfer recipe with URA and Qwen Code. These are two logs from the same task and training scene pool. The second log checks sensitivity to different command histories.

| Logged work per pass | First run | Second run |
| --- | ---: | ---: |
| Episodes | 180 | 186 |
| Successes | 105 | 103 |
| Single-command programs | 610 | 636 |
| Two-command programs | 13 | 24 |
| Commands | 636 | 684 |
| Requested task controls | 11,863 | 12,854 |
| Executed task controls before reuse | 11,472 | 12,443 |
| Decision observations, including the initial view | 803 | 846 |

Legacy rollout summaries omitted program boundaries. We matched each motion after the reset prefix to a unique successful `run_program` interval in its bound gateway session. Calls without executed commands contributed no decisions to this replay. Early termination stopped the current command and skipped the remaining controls. Pre-reset work is outside the task control counts.

For both local studies [the receipt check](receipts.py) recomputed the ordered control vectors, terminal flags and rewards after removing only the requested observation view. All 24 trial digests agreed with their corresponding training log. The recipe's final reward is the binary simulator success flag. Separately, every trial reproduced the stock replay's observation sequence at decision points, including both JPEG views, and final physical checkpoint for each episode. The image comparison uses fresh renders on this host. The historical training logs supply actions and outcomes.

## Local replay

[First study](execution/recorded-60.json) · [Second study](execution/recorded-62.json) · [Arm definitions](../../simulation-execution.md#build-and-compare)

One pass in the listed order and one in reverse used fresh workers and caches per arm. We sum episodes and divide by summed group wall time. Each group ran three simulators concurrently. The next group began after the previous one finished. Startup and the initial warmup step were excluded, while prefix preparation, tools and final state checks were timed. Percentiles pool the two passes. Shared device and CPU load varied during the study.

| Arm | First, ep/s | Second, ep/s | First / second group p95, s | First / second physical controls per pass | Pooled rate vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 1.594 | 1.503 | 2.901 / 3.049 | 11,472 / 12,443 | 1.00× |
| Combined | 4.200 | 4.182 | 1.563 / 1.645 | 4,185 / 4,818 | 2.71× |
| Projected | 4.113 | 4.242 | 1.633 / 1.540 | 4,044 / 4,605 | 2.70× |
| Actuation | 4.806 | 4.848 | 1.331 / 1.324 | 4,185 / 4,818 | 3.12× |
| Fused | 5.262 | 5.052 | 1.274 / 1.248 | 4,185 / 4,818 | 3.33× |
| Integrated | 4.826 | 5.384 | 1.327 / 1.180 | 4,044 / 4,605 | 3.29× |

The [earlier synthetic workload](../2026-12-17/libero-execution.md#when-a-program-contains-two-commands) combined 636 commands into 469 programs. The original agent history had 623 programs with motion. Sharing across observation views removed 141 of 4,185 physical controls in the first log and 213 of 4,818 in the second. Those reductions of 3.37% and 4.42% were smaller than the synthetic 20.1%. A saved transition can still require restoration, validation and a camera read.

Fused was fastest on the first log and integrated on the second. The difference across both logs was 1.65 seconds over 732 episodes. Use fused as a local training candidate. This two-pass comparison on a shared machine does not establish a consistent ordering between the two.

Including all four measured worker startups and warmups per arm increases total time to 491.09 seconds for the reference, 159.56 for fused and 159.93 for integrated. The corresponding fused throughput ratio is 3.08×. Each trial starts fresh simulator processes. The host could retain filesystem and compiler caches, so these numbers do not represent a clean installation.

## Where the work went

A separate [instrumented pass](execution/profile.json) over the 60 recorded groups enabled inclusive MuJoCo timers in all five arms. Each replay also executed 869 uncached reset controls. The engine timers cover the control chunks. Standalone observation and restore operations can perform additional forward calls outside those chunks.

| Work in one pass | Reference | Combined | Actuation | Fused | Separate camera |
| --- | ---: | ---: | ---: | ---: | ---: |
| Physics substeps | 308,525 | 126,350 | 126,350 | 126,350 | 126,350 |
| Recorded collision calls | 925,559 | 126,350 | 126,350 | 126,350 | 126,350 |
| Rendered camera frames | 1,696 | 514 | 514 | 514 | 514 |
| Advance, worker s | 253.20 | 45.59 | 40.27 | 40.01 | 43.08 |
| Controller callback, worker s | 116.74 | 16.35 | 10.37 | 8.51 | 15.62 |
| Collision, worker s | 81.04 | 12.43 | 12.55 | 13.19 | 10.26 |
| Constraint, worker s | 40.16 | 6.42 | 6.80 | 7.22 | 6.82 |
| Camera rendering, worker s | 5.52 | 3.46 | 1.29 | 1.35 | 1.06 |
| JPEG encoding, worker s | 0.98 | 0.32 | 0.35 | 0.37 | 0.39 |
| Snapshot / restore, worker s | 0.04 / 0.44 | 0.23 / 1.13 | 0.23 / 1.24 | 0.25 / 1.21 | 0.32 / 1.13 |

Worker durations overlap across processes and nest within other stages. For example, stock controller time includes forward work. Native clipping and finger integration run outside the callback in the actuation and fused arms. Stage durations cannot be added to recover wall time or isolate Python overhead. Use the uninstrumented trials for speed comparisons.

The separate renderer served 263 calls in 260 batches including warmup, with three batches of two. Its p95 queue wait was 2.04 ms. The sum of per-process startup peak RSS readings was 2,426 MiB for three stripped physics workers and one renderer, compared with 4,736 MiB for three combined workers. Process peaks can occur at different times and include shared pages. These readings describe host processes only.

### Python calls and CPU cost

The [single-core diagnostic](python_cost.py) ran demos 0–7 of the table-center bowl task directly in the headless worker. All four paths executed the same 768 controls. Each demonstration ran once with process CPU and wall clocks, then again under `cProfile` for [call counts and self time](execution/python-cost.json). Both passes matched the archived control outcomes. Resets, snapshots, transport, reuse and image work were outside the measurement.

| Physics settings | CPU s | Wall s | Python calls in profiled pass | Python frame self time, s |
| --- | ---: | ---: | ---: | ---: |
| Reference | 13.545 | 13.547 | 3,890,219 | 6.274 |
| Combined | 5.615 | 5.615 | 1,537,298 | 3.218 |
| Actuation | 4.686 | 4.687 | 1,002,761 | 2.242 |
| Fused | 4.342 | 4.344 | 753,161 | 1.731 |

The unprofiled worker used approximately one CPU core. Relative to stock, the fused configuration made 80.6% fewer calls into Python functions. Self time sums exclusive times of Python code objects. It includes native operations without separate profiler events and is sensitive to instrumentation. The difference in self time cannot be subtracted from unprofiled wall time.

## Worker placement

With a Windows controller and Linux simulator processes, [the first log over SSH](execution/ssh-60.json) produced identical per-episode records to the local run. The controller read the same initial states and demonstration prefixes. The worker host handled all simulator and camera work. Wire counters include both directions at the MessagePack layer, before SSH framing.

| Arm | Episodes/s | Group p50 / p95 / p99, s | RPCs in two passes | MB per pass |
| --- | ---: | ---: | ---: | ---: |
| Reference | 1.113 | 2.436 / 4.291 / 5.054 | 2,416 | 20.55 |
| Fused | 2.086 | 1.404 / 2.513 / 3.040 | 6,056 | 35.17 |
| Integrated | 3.581 | 0.759 / 1.746 / 2.225 | 1,699 | 24.07 |

Integrated combines bundled replies with sharing across views. To isolate bundling we also ran the original [one-command workload](../2026-12-15/bench/transition65/choices.json) [locally](execution/singles.json) and [over SSH](execution/ssh.json). The two compared arms executed 4,044 task controls per pass and differed only in the transport option.

| One command per program | Local ep/s | Local group p95, s | SSH ep/s |
| --- | ---: | ---: | ---: |
| Reference | 1.511 | 3.054 | 1.128 |
| Physics only | 3.387 | 1.464 | — |
| Reuse only | 2.011 | 3.671 | — |
| Combined | 4.446 | 1.574 | 2.001 |
| Separate camera worker | 4.253 | 1.578 | — |
| Bundled replies | 4.082 | 1.641 | 2.832 |
| Native actuation | 4.744 | 1.413 | — |

Bundling reduced worker calls from 3,036 to 848 per pass. Its measured effect changed with placement. The SSH and local studies used separate rendering devices and controllers. Compare arms within each deployment. All final physical states for these 180 episodes also matched the recorded layout. Eight episodes had different observation sequence digests across layouts because the extra intermediate decisions request additional views.

## Panda feedback

The isolated workers used MuJoCo 3.9.0, NumPy 1.26.4, SciPy 1.17.1 and one BLAS thread. The training host used Python 3.11.11, robosuite 1.4.0 and Numba 0.65.1. The second environment used Python 3.12.13, robosuite 1.4.1 and Numba 0.68.1 from the [pinned worker setup](../../../recipes/libero/requirements-sim.txt). Replay used an Intel Xeon Platinum 8468 CPU and an NVIDIA H100 80GB HBM3 with driver 575.57.08, 160 × 160 scene and wrist views and a 20 Hz controller. The feedback-only checks used headless physics workers.

Each suite covers three tasks and all 50 public demonstrations per task. Within each runtime, the compiled path agreed with stock robosuite on every raw torque before clipping, the sequence of non-image readings, grasp or midpoint snapshot, final checkpoint, control count, success and termination. The hash covers seven little-endian doubles per tick. Each runtime checked 829,650 substeps, or 5,807,550 scalar feedback values. Each matched 144/150 successful Spatial episodes and 129/150 successful Goal episodes. The other 27 demonstrations also entered the comparisons.

The timed ablation changed only `fused_osc` on top of native actuation. It used demonstrations 0–7 four times, alternating the first worker for each pair. Each row below represents 96 pairs. Times cover step requests with up to ten controls, including IPC, without reset, snapshots, torque auditing or cameras.

| Runtime / suite | Controls per arm | Stock feedback, controls/s | Compiled feedback, controls/s | Change |
| --- | ---: | ---: | ---: | ---: |
| [3.11 Spatial](execution/osc-311-spatial.json) | 9,776 | 161.03 | 172.30 | +7.00% |
| [3.11 Goal](execution/osc-311-goal.json) | 11,032 | 258.71 | 279.80 | +8.15% |
| [3.12 Spatial](execution/osc-312-spatial.json) | 9,776 | 159.51 | 169.90 | +6.51% |
| [3.12 Goal](execution/osc-312-goal.json) | 11,032 | 249.62 | 275.11 | +10.21% |

### Why the asset version matters

Across the two **stock** runtimes 294 of 300 control traces matched exactly. Six middle-drawer demonstrations differed at IDs 16, 17, 22, 28, 42 and 43. Their midpoint states, control counts and success flags matched. Their torque streams, observations and final states differed. Repeating these six and two unaffected controls in reverse order reproduced the original hashes in each runtime.

The 1.4.1 Panda model includes `robot0_link7_collision`, absent from the 1.4.0 model in these environments. In each differing episode the first torque mismatch was one tick after that geometry first touched another object. A [disposable diagnostic](drawer.py) masked only this geometry's collision bits in a separate 1.4.1 CPU worker. All eight [result records](execution/drawer.json) then matched the 1.4.0 reference. The diagnostic mask never enters a benchmark arm, training job or checkpoint. Preserve the full collision model and compare optimizations within one pinned version.

## Training overlap

These [historical intervals](execution/historical.json) are relative to the first recorded event in each previous run. They predate the new controller. Overlapping reset, step, reuse, snapshot and recovery requests count once. Intervals include queueing and transport. Timed model calls cover retained responses and omit post-terminal calls.

| Historical run | Elapsed, s | Environment, s | During training, s | Outside training, s | Outside both training and timed calls, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| First, one restart | 2,223.87 | 222.54 | 134.75 | 87.79 | 21.84 |
| Second | 1,278.72 | 218.97 | 137.48 | 81.48 | 15.06 |

Both reached 36 optimizer updates. Their historical rates were 58.28 and 101.35 updates/hour, including the first run's interruption. They used different seeds and device conditions. The final column can overlap publication, unmeasured model calls and other work. Estimating time to a held-out score requires new paired runs.

## Reproduce

From the checkout root, check the archived inputs, digests, control counts, timing summaries and overlap with the Python standard library. The compact records keep one copy of each matching episode row and retain the digest for every trial. Raw images, torque arrays, model tensors and private gateway logs are excluded.

```bash
python -S docs/evidence/2026-12-18/verify.py
```

The [input fingerprints](execution/inputs.json) cover the initial state and ordered control arrays of demos 0–49 for each task. The Spatial files were present on the simulator host. The three [Goal files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal) were verified against the pinned dataset file hashes. The benchmark consumes only the initial state and actions. With h5py installed, check your files and rerun the single-core probe on an available CPU.

```bash
evidence=docs/evidence/2026-12-18
"$LIBERO_PYTHON" "$evidence/verify.py" --data "$LIBERO_DATA"
taskset -c "$CPU" "$LIBERO_PYTHON" "$evidence/python_cost.py" "$LIBERO_DATA" runs/python-cost.json
```

The CPU probe checks against the 3.11 host's exact observation and state digests. Use the same simulator and assets for this check.

Follow the [worker setup and feedback checks](../../simulation-execution.md#check-the-controller-before-timing-it). Use a new directory per study. Set `GPU` to an available rendering device. The recorded studies used the training host's simulator environment. The numbers below refer to rollout group counts.

```bash
evidence=docs/evidence/2026-12-18
for n in 60 62; do
  "$LIBERO_PYTHON" -m recipes.libero.execution_study "runs/recorded-$n" \
    --source "$evidence/execution/choices-$n.json" --layout recorded \
    --data "$LIBERO_DATA" --gpus "$GPU" --repeats 2 \
    --arms reference combined projected actuation fused integrated
done
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/singles \
  --data "$LIBERO_DATA" --gpus "$GPU" --repeats 2 \
  --arms reference physics reuse combined scheduled bundled actuation
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/profile \
  --source "$evidence/execution/choices-60.json" --layout recorded \
  --data "$LIBERO_DATA" --gpus "$GPU" --repeats 1 --engine-timers \
  --arms reference combined actuation fused scheduled
```

For [remote workers](../../simulation-execution.md#run-workers-over-ssh), use the same inputs with `--host`, `--worker-root` and `--python`. Select `reference combined bundled` on singles and `reference fused integrated` on the recorded first log. To recheck the action vectors, supply the original trusted training directory and the replay directory to `PYTHONPATH="$PWD" python "$evidence/receipts.py" "$TRAINING_RUN" runs/recorded-60`. To reproduce the separate contact diagnosis use the pinned 1.4.1 worker and run `"$LIBERO_PYTHON" "$evidence/drawer.py" "$LIBERO_DATA" runs/drawer.json`.

### Matched training protocol

Export the jobs without starting workers. Run the [external training setup](../2026-12-15/libero.md#reproduction) with a local Qwen3.5-4B checkpoint, the same simulator build for both jobs, one free actor GPU and one free policy/render GPU. Check availability before each launch. Both jobs use rank-8 LoRA, three episodes per group and a target of 36 committed updates. The training and evaluation seeds below fix different sources of randomness. Decisions can still diverge with asynchronous completion and publication timing.

```bash
python -m recipes.libero.execution_study runs/paired-812 \
  --plans-only --training-seed 812 --arms reference fused
# Select one arm at a time. Use the same allocation and a new output directory.
arm=reference
export OUT="$PWD/runs/paired-812/$arm"
roboareal train --config "runs/paired-812/jobs/$arm.json" --max-restarts 1
roboareal verify --all "$OUT"
roboareal evaluate "$OUT" --output "$OUT-panel" --steps 0 12 24 36 \
  --seeds $(seq 16 49) --sampling-seed 1872 --policy-gpu "$POLICY_GPU" \
  --render-gpus "$POLICY_GPU" --port 29881
# After repeating with arm=fused
roboareal compare runs/paired-812/reference-panel --against runs/paired-812/fused-panel
```

Check initialization digests, policy lag, discarded groups, supervised response tokens, updates per hour, and success relative to each job's own starting checkpoint. Evaluate each of the 34 held-out initial states with both agents. Compare time to the same score only when both runs reach it.
