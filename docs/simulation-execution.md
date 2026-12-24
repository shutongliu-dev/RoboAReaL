# LIBERO simulation for RL rollouts

The [execution job](../configs/libero-execution.json) uses a smaller MuJoCo loop for the stock LIBERO Panda. It keeps 20 Hz OSC_POSE decisions, 25 feedback updates per control, contact dynamics, the gripper integrator, solver warm starts, reward and early termination. A decision still returns both JPEG views. Existing jobs keep the [reference implementation](../configs/libero-transfer.json).

Use one simulator build, graphics driver and JPEG codec throughout a run. Changes to physics options produce separate checkpoint contracts and reset namespaces. Keep the original model, dataset, task, policy and training budget fixed when comparing performance. The example job leaves fine-grained timing off. Set `options.adapter_options.execution.profile=true` for a diagnostic run.

On the [CPU replay with software EGL](evidence/2026-12-17/libero-execution.md), the combined job processed 1.243 episodes/s over two passes. The reference processed 0.482. All 180 episode records matched in every pass. Use a separate training experiment to measure policy updates per hour.

The [H100 replay and torque checks](evidence/2026-12-18/libero-execution.md) use recovered program boundaries, the original control vectors and an NVIDIA EGL renderer. The `fused` arm reached 5.262 episodes/s against 1.594 for the reference on the first 180 episodes. MuJoCo and the controller ran on the CPU. The [recorded input](evidence/2026-12-18/execution/choices-60.json) contains command names and program lengths and omits prompts, images and tensors.

## Run a comparison

Use a RoboAReaL source checkout on a Linux simulator host. The optional recipes and C++ sources live outside the trainer wheel. Install LIBERO, robosuite 1.4.1, MuJoCo 3.9.0, NumPy, h5py, Pillow, MessagePack and their runtime dependencies in the simulator interpreter. Configure LIBERO's asset and BDDL paths. Use the same public [demonstration data](evidence/2026-12-15/libero.md) as the transfer recipe. The main replay needs the table-center HDF5 file under `$LIBERO_DATA/libero_spatial`.

### Prepare a new simulator interpreter

Skip this step if a worker interpreter is already configured. On Linux x86-64 with Python 3.12, system EGL libraries, build tools and Python headers, use the pinned [simulator requirements](../recipes/libero/requirements-sim.txt). These commands run from the RoboAReaL checkout. Choose a fresh directory for `SIM` and point `LIBERO_DATA` at the dataset root.

```bash
export SIM="$PWD/runs/libero-runtime"
export LIBERO_DATA=/path/to/datasets
python3.12 -m venv "$SIM/venv"
"$SIM/venv/bin/python" -m pip install -r recipes/libero/requirements-sim.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$SIM/LIBERO"
git -C "$SIM/LIBERO" checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
"$SIM/venv/bin/python" -m recipes.libero.prepare_worker "$SIM/LIBERO" "$SIM/runtime" --data "$LIBERO_DATA"
export LIBERO_PYTHON="$SIM/runtime/libero-python"
```

The launcher sets the LIBERO import path, asset paths, CPU thread limits and cache locations only for its children. Keep the source tree at the same path. To use Mesa on a CPU-only machine, add `--software-egl` to the `prepare_worker` command and use device 0. For a remote worker that never reads a demonstration, omit `--data` there. The controller still needs access to the HDF5 files, h5py and MessagePack. Model training uses its own [training environment](external-training.md).

### Build and compare

The ordinary native build needs a C++17 compiler, Python headers and pybind11. It links the MuJoCo library from this interpreter, without replacing the system library. Rebuild after updating the interpreter, wheel or native sources. Compilation is explicit and happens before any workers start.

```bash
# Set LIBERO_PYTHON and LIBERO_DATA first if using an existing environment.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$LIBERO_PYTHON" -m pip install pybind11
"$LIBERO_PYTHON" -m recipes.libero.native.build
"$LIBERO_PYTHON" -m recipes.libero.native.check
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/libero-check \
  --data "$LIBERO_DATA" --gpus 0 --groups 2 --repeats 1 \
  --arms reference combined --profile
```

The native check exercises a contacting body with Euler and both implicit integrators. It checks the whole integration vector, controller cadence, early termination and rejection of invalid inputs before motion. It also compares 125 ticks of shuffled arm and finger actuator commands byte for byte with a NumPy implementation, including saturation and reversal. It runs without LIBERO or a GPU.

Select a free rendering GPU for the study. For a first run without a compiler, select `--arms reference python` and skip the pybind11, build and native check commands. The Python path uses the stock MuJoCo split integrator and the original Python OSC. The full study defaults to two trials in opposite order with fresh workers and caches for each arm. It never starts training.

```bash
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/libero-study \
  --data "$LIBERO_DATA" --gpus 0 --repeats 2 \
  --arms reference whole physics reuse combined
```

Each output directory must be new. The runner warms every slot, resets the timing counters and replays equal-width groups through the actual tool handler and scheduler. It times all group work including prefix setup, state transfer, observations, tools and final verification. Startup is separate. Each subsequent arm checks the first arm's per-episode observation sequence digest and final physical state digest, control count and outcome. The report is written before a mismatch causes a nonzero exit. The original actions and historical outcomes come from [60 logged groups](evidence/2026-12-15/bench/transition65/choices.json). For a different run, pass `--source` with a training directory or exported `choices.json`.

The default `--layout singles` issues one program per command. `--layout pairs` groups adjacent commands synthetically. Use `--layout recorded` for real boundaries. A terminal control stops the program immediately, including when it ends inside the first command.

New jobs record `program_lengths`. When reading a legacy training directory, the recorded layout can recover missing lengths from each episode's gateway trace. It checks the binding, prefix, command sizes, call order and time intervals. Each post-reset motion must belong to one completed program. Invalid attempts and calls after termination add no motion. Missing or ambiguous evidence raises an error. A standalone choices file needs explicit lengths for this layout.

| Arm | What changes from the reference |
| --- | --- |
| `reference` | Original step, both views, 16 MiB reset cache |
| `whole` | Original 16 MiB full-command reuse, fresh images, recompute terminal commands |
| `physics` | Native rigid-body stepping with eager local rendering and the original reset policy |
| `views` | Defer unobserved images and cache the current frame pair |
| `reuse` | Original simulation with cached reset images, terminal and image sharing, 16 MiB transition budget |
| `combined` | Physics, views and reuse together |
| `python` | Combined settings with Python orchestration and MuJoCo `mj_step1/2` |
| `scheduled` | Combined settings with stripped physics assets and a separate scheduled rendering worker |
| `bundled` | Combined settings with a verified snapshot included in step and restore replies |
| `projected` | Combined settings with physical transitions shared across state-only and camera requests |
| `actuation` | Combined settings with native torque clipping and finger integration after each stock OSC update |
| `fused` | Actuation plus the compiled Panda feedback function, with regular local observations |
| `integrated` | Fused feedback plus cross-view sharing and bundled worker replies |

Every arm writes a job under `jobs/`. To export only, use `--plans-only` and select the arms you want. The jobs share model, training parameters and data bindings. Add `--training-seed 812` to set the same initialization, training and serving seed in each exported job. It leaves the replay inputs unchanged. Assign each job a distinct `OUT` and keep the same device allocation. Follow the [training and held-out evaluation procedure](evidence/2026-12-15/libero.md#reproduction). Pass the same `--sampling-seed` to each evaluation to pair model draws by task and request ordinal. Record throughput, reward, trained response tokens, policy lag and time to the same held-out score. Offline replay does not measure model training speed.

### Measure training time to a held-out score

Use the [training study](../recipes/libero/training_study.py) after checking the fused controller on your target machine. Install the [external agent dependencies](external-training.md) in addition to the simulator setup above. Set `MODEL`, `LIBERO_DATA`, `LIBERO_PYTHON` and the agent paths. Reserve two GPUs and ports 29871 and 29992. Run from the repository root in the trainer environment.

```bash
export TRAIN_GPU=0 POLICY_GPU=1
python -m recipes.libero.training_study runs/pair-812 --dry-run
python -m recipes.libero.training_study runs/pair-812 --target-hits 42
python -m recipes.libero.training_study runs/pair-812 --report-only
```

The dry run validates both job configurations without opening a simulator or loading the model. A new study saves the resolved plan locally, then trains, verifies all checkpoints and evaluates each arm sequentially. Use the same arguments plus `--resume` after an interruption. The launcher checks the saved plan and reuses complete cases. Check for [stale agent workspaces](evaluation.md) before restarting. Use a fresh output directory for each repeat, for example `runs/pair-2027 --training-seed 2027 --reverse` to run fused first.

Both arms use training seed 812 by default. Evaluation uses sampling seed 731, stable task workspaces and the same 34 held-out demos (16–49) with URA and Qwen Code. Choose the target before launching. The default 42/68 comes from the [earlier continuation runs](evidence/2026-12-15/libero.md). The study checks initial adapter equality and matches every evaluated digest to the corresponding training journal.

Read `comparison.json` for each arm's change from its own step zero. The fused arm's `against` fields compare with the reference at the same update. The two ratios answer different questions.

- `updates_per_hour_ratio` divides fused by reference throughput over the [recorded training interval](../roboareal/metrics.py), including rejections and restarts. Allocated GPU hours multiply that interval by the number of distinct planned GPUs. They exclude startup and separate evaluation.
- `target_speedup` divides reference by fused training time to the first observed qualifying checkpoint at step 0, 12, 24 or 36. Time starts at first admission and ends at that checkpoint's routing commit. The report does not interpolate. The ratio is null if either baseline already qualifies or either run misses the target.

Keep the resolved plan and job files private because they include machine paths. The offline report needs the original study directory and reads only saved receipts. Use multiple paired seeds to assess run-to-run variation.

### Reuse a completed reference for Integrated

With the original environment, devices, seed options and target, run the following in the same study directory layout. The dry run checks the reference training journal and all four evaluation panels without starting a model. A missing case or changed reference configuration blocks the launch.

```bash
python -m recipes.libero.training_study runs/pair-812 --add-integrated --dry-run
python -m recipes.libero.training_study runs/pair-812 --add-integrated
python -m recipes.libero.training_study runs/pair-812 --add-integrated --report-only
```

The launcher verifies the archived weights and trains only `integrated`, which enables bundled reads and shared views on top of the fused simulator. It keeps the original plan and reference panel intact. The new plan and comparison use `study-integrated.json` and `comparison-integrated.json`. To continue an interrupted Integrated launch, use `--add-integrated --resume`. Record other workloads on the host when comparing throughput across different time windows.

### Check the controller before timing it

`execution.fused_osc` is off by default. It needs the stock fixed-gain Panda OSC_POSE, robosuite 1.4.0 or 1.4.1 with Numba enabled, a `lean` or `native` worker, `direct_controller` and `compact_kinematics`. It keeps robosuite's orientation error, operational-space matrices and nullspace functions. The surrounding array operations run in one compiled function with fast math disabled. The first feedback sample must agree byte for byte with the stock controller before actuation. Run the full check below whenever the simulator, BLAS, compiler or hardware changes. A first-sample check alone cannot establish equivalence.

```bash
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/controller-plans \
  --plans-only --arms reference actuation fused integrated
execution() {
  "$LIBERO_PYTHON" -c 'import json,sys
cfg=json.load(open(sys.argv[1]))["options"]["adapter_options"]["execution"]
print(json.dumps(dict(cfg, lazy_render=False, cache_render=False)))' \
    "runs/controller-plans/jobs/$1.json"
}
for suite in spatial goal; do
  "$LIBERO_PYTHON" -m recipes.libero.dynamics_bench "$LIBERO_DATA" "runs/check-$suite" \
    --suite "$suite" --execution "$(execution fused)" --audit-torques --demos $(seq 0 49)
  "$LIBERO_PYTHON" -m recipes.libero.dynamics_bench "$LIBERO_DATA" "runs/time-$suite" \
    --suite "$suite" --reference-execution "$(execution actuation)" \
    --execution "$(execution fused)" --repeats 4
done
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/recorded-60 \
  --source docs/evidence/2026-12-18/execution/choices-60.json --layout recorded \
  --data "$LIBERO_DATA" --gpus 0 --arms reference combined projected actuation fused integrated
```

This requires all three demonstration files in each suite. The first command per suite checks every raw torque before clipping. It compares seven little-endian doubles per substep, retains SHA-256 digests, and reports the first mismatching control, substep and joint using zero-based indices. A trace ending early has no mismatching joint. Audit traffic and callback work are excluded from speed comparisons by running the second command without instrumentation. That comparison changes only `fused_osc` and alternates the first worker across tasks, demonstrations and repeats. The experimental Eigen controller runs entirely inside its native loop and cannot use this audit.

### Run workers over SSH

The controller can run on the simulator host or use an [existing noninteractive SSH alias](simulator-workers.md). The remote host needs a reachable SSH port, a trusted host key, the same checkout, a configured simulator interpreter, LIBERO assets and the native extension built there. Keep keys in the normal SSH agent or secret store. For a nonstandard port, set the port and user on the alias. Run this from the controller after its connection succeeds.

```bash
ssh -o BatchMode=yes lab-gpu 'hostname && nvidia-smi -L'
python -m recipes.libero.execution_study runs/remote-check \
  --data "$LIBERO_DATA" --gpus 0 --host lab-gpu \
  --worker-root /srv/RoboAReaL --python /srv/sim/bin/python \
  --groups 2 --repeats 1 --arms reference combined
```

If SSH reports `Connection refused` or times out, check the route, TCP access policy, SSH listener and port first. The server cannot authenticate a key until a connection is established. For `Permission denied (publickey)`, check the selected account, SSH agent identity and authorized public key on the server. Verify the host fingerprint through a trusted channel.

The controller reads the demonstration HDF5 files locally. The Python and checkout paths, physics and camera devices belong to the worker host. Remote workers use framed MessagePack over SSH. In a training job set `options.adapter_options.host`, `worker_root` and `python`, or set `LIBERO_PYTHON` to the remote interpreter when using the exported template. This only places simulation processes. The training and policy servers retain their existing placement.

When each command is followed by several state reads, try `execution.bundle_reads=true` or select the `bundled` arm. The worker snapshots its current world after every step or restore. It also reads the non-image observation after a restore. The client retains a private copy until the next mutation, reset, failure or close. It can then check a transition using the newly measured snapshot and observation without extra network round trips. These values stay outside the agent's response. Leave this option off for workloads that rarely read state. Each forwarded snapshot adds bytes to the mutation reply. Use the `bundled_simulator_reads` training counter alongside `simulator_rpc` to check the tradeoff.

## Code structure

The simulator is an optional recipe. The training package only handles generic observation requests, checkpoints and scheduling. A worker owns one live world and imports the simulator after EGL is configured.

| Change | Entry point | Responsibility |
| --- | --- | --- |
| Tool behavior | [BowlTransfer](../examples/blackbox_agent/libero_transfer.py) | Translate one or two commands into controls and decide which camera frames the agent sees |
| World lifecycle | [LiberoEnvironment](../recipes/libero/worker.py) and [PandaCheckpoint](../recipes/libero/checkpoint.py) | Own one world, save controller state and restore a verified boundary |
| Feedback and dynamics | [Executor](../recipes/libero/execution.py), [ArmKinematics](../recipes/libero/kinematics.py) and [native code](../recipes/libero/native/bindings.cc) | Validate the model and preserve feedback, integration and success-check order |
| Generic reuse | [Control views](../roboareal/simulation/controls.py), [reset](../roboareal/rollout/reset.py) and [transitions](../roboareal/transitions.py) | Match requests by state and controls, enforce advertised capabilities and check restored results |
| Worker placement | [LiberoAdapter](../recipes/libero/env_adapter.py) and [RenderPool](../recipes/libero/rendering.py) | Launch isolated workers, route snapshots and verify camera replies |
| Evaluation | [Replay inputs](../recipes/libero/replay.py), [demonstrations](../recipes/libero/demonstrations.py) and [study runner](../recipes/libero/execution_study.py) | Keep recorded command boundaries, human demonstration controls and experiment settings independent |

## What runs inside a physics tick

[Execution](../recipes/libero/execution.py) checks a headless fixed-gain Panda OSC_POSE without interpolation. An unsupported combination raises an error. There is no fallback to a different controller. All changes are opt-in under `options.adapter_options.execution`.

1. `backend=lean` omits the per-tick robosuite observable graph and unused observation dictionaries. It calls the stock post-action hook and checks task success after each control. The reward precedes LIBERO object updates and the success check follows them.
2. `direct_controller` omits robot history buffers. `compact_kinematics` computes one site Jacobian and gathers the arm's 7 × 7 block from MuJoCo's sparse inertia representation. It preserves the reference array layout and an existing first-tick OSC sample on restore.
3. `split_step` computes position and velocity once, obtains fresh OSC torques and gripper commands, then evaluates actuation, constraints and integration. It requires compact kinematics and rejects RK4 and application callbacks. `disable_sensors` only accepts the known unused force/torque sensors. `disable_energy` and sensor flags are scoped to the chunk.
4. `backend=native` executes an action matrix in C++. It still calls the stock Python controller at each physics tick. `rigid_pipeline` replaces the split functions with a [shorter sequence of public MuJoCo components](../recipes/libero/native/rigid.h). It omits camera/light updates, flex, tendons, sensors and energy bookkeeping within each tick. It requires the tested MuJoCo 3.9.0 headers and runtime, one unthreaded rigid world, no sleep, plugins or custom callbacks, disabled energy and sensors, and Euler or implicit integration. It rejects unsupported features before advancing. It retains collision detection, mass factorization, island construction, constraint solving and integration. A normal forward pass refreshes camera poses at a complete command boundary.
5. `lazy_render` requests only robot state during reset prefixes and between two calls inside a tool program. `cache_render` keeps one pair of images until reset, step or restore. An action that ends an episode always returns the full terminal observation.
6. `native_actuation` binds seven arm and two finger actuator IDs and their limits once per chunk. C++ clips each torque and integrates the fingers at the full feedback rate. Python receives the final torque and gripper state before the reward and success hooks run. It requires `backend=native` and `direct_controller=true`.

The alternative `native_osc` uses Eigen for the remaining ticks after the first Python control update. Its factorization and pseudoinverse can round differently. It needs `--osc` at build time, Eigen3 headers (`--eigen /path/to/eigen3`, a cmeel-eigen installation or the system include path) and `allow_numerical_changes=true`. The separate `coalesce_forward` experiment also needs that opt-in. The recommended job uses neither. A matching success bit alone cannot establish equivalence.

## Reuse and rendering

`options.reset_cache_images` uses the existing reset cache budget. `options.transition_options.images` stores camera sets alongside transition checkpoints. Both require an explicit deterministic image contract. The reader restores into its own world, hashes a new snapshot, re-reads non-image fields and verifies the reconstructed observation digest. Image hits do not test the destination renderer. Leave these options disabled when testing independent renderer agreement.

With `transition_options.share_views=true` and `images=true`, the same control matrix can occur inside one program and at the end of another. The worker must guarantee that the state-only observation is exactly the full observation with `images` removed. The first full reader of a state-only entry renders and checks the image pair against the non-image fields. Further readers share those images within the transition budget. Concurrent requests produce a single pair. Interior progress points keep separate keys. The `cross_view_hits` and `camera_fills` counters measure physical hits across views and new renders for those hits.

`transition_options.terminal` installs a sealed terminal checkpoint. It cannot serve as a live decision or recovery root. A new reset or live restore is required before another action. `segment_controls` optionally shares aligned prefixes of different control matrices. A progress segment records only the control clock, reward, success and termination. It cannot supply a decision view and never adds an extra solver pass. The final command retains a whole-command entry so exact hits cost a single restore. The default stride is zero. Enable it only when divergent commands have enough common controls to amortize the additional state transfers. All entries compete for one byte budget.

For independent cameras, set `options.resources` to `{"env":6,"render":1}` and `options.adapter_options.render_service` to `{"max_batch":4,"window_ms":1,"max_pending":256,"cache_bytes":0}`. A headless physics worker sends immutable snapshots only on demand. One isolated process per render lane reconstructs state and returns ordered frame pairs. Batching amortizes IPC and the renderer processes each snapshot sequentially. Every reply must match both the requested state hash and the physics worker's non-image observation. Only transport failures get one retry. Local rendering remains the default.

`strip_visual_assets=true` under `execution` is available only for separate LIBERO Spatial physics workers. Before compilation the worker removes texture payloads and replaces visual-only mesh slots with small, non-colliding spheres. Geom names and IDs stay available for robosuite. The compiler must exclude the visual group from inertia. Explicitly referenced geoms, collision meshes and any shared mesh still in use are preserved. Only the camera workers compile full visual assets. The foreground and rendering contracts use the same original XML digest. The asset option participates in the execution contract.

## Physics-only audit and diagnostics

This paired check also needs the cookie-box and ramekin Spatial demonstration files. It alternates which configuration runs first, checks contact at the grasp, and hashes both the grasp and end states plus the non-image readings. It measures step RPCs including control work and IPC. Resets, snapshot calls and image rendering are excluded from the timed interval.

```bash
execution=$("$LIBERO_PYTHON" -c 'import json
c=json.load(open("configs/libero-execution.json"))["options"]["adapter_options"]["execution"]
print(json.dumps(dict(c,profile=False)))')
"$LIBERO_PYTHON" -m recipes.libero.dynamics_bench "$LIBERO_DATA" runs/libero-dynamics \
  --execution "$execution" --chunk 10
ROBOAREAL_TEST_LIBERO="$LIBERO_DATA" ROBOAREAL_TEST_NATIVE=1 LIBERO_GPU=0 \
  "$LIBERO_PYTHON" -m unittest discover -s tests -p 'test_libero*.py'
```

For individual experiments, `python -m recipes.libero.execution_bench --help` provides controls for cache budgets, segmentation, render workers and matching a reference report. The study's `--profile` enables per-stage counters in all arms. For deeper inspection use `--engine-timers` on the study or set `engine_timers=true` alongside `profile=true` in an execution JSON object. MuJoCo's global time callback is installed only inside the isolated worker for the duration of the control chunk. It adds overhead. The rigid path directly invokes lower-level components, so the enclosing stock `mj_step` timer does not count those calls.

Add `--suite goal` to the dynamics command and use a fresh output directory to check bowl placement, plate pushing and opening the middle drawer. These runs require the three corresponding LIBERO Goal HDF5 files listed in [the task registry](../recipes/libero/worker.py). A push or a slide need not close the fingers on a movable body. These cases compare at the midpoint and at completion and retain contact counts. Use full assets for Goal.

In training, `resource-profile.json` stores service batch sizes, cache statistics and transport counters. `roboareal status RUN --summary` shows `simulator_transport_last_session` for the last closed process, including wire bytes, calls, failed calls, read requests and reads served locally. The `physical_transitions.control_reuse_fraction` field only counts task controls in committed trajectories. It excludes reset prefixes and retries.

With profiling enabled the summary also includes `simulation_last_session`. Stage totals can overlap across workers and nest inside other stages. The bounded p50/p95/p99 histograms describe cumulative time per RPC, with upper-bin rounding up to 6.25%. Use elapsed group wall time for throughput. No action vectors, camera bytes or simulator states are included in the timing payloads.
