# Simulation and replay

## ManiSkill

On Linux, point `MANISKILL_PYTHON` at a [ManiSkill environment](training.md#runtime-environments). This CPU example uses a scripted policy and checks restored outcomes against replay.

```bash
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
python -m recipes.rua.benchmark --cpu-workers 2 \
  --maniskill-python "$MANISKILL_PYTHON" --warmup --seeds 2 --branches 4 \
  --output runs/cpu-demo
python -m recipes.rua.report runs/cpu-demo
```

Use a fresh output directory. Check `summary.json` for timings and `certification.json` for outcome checks.

RUA training renders the agent camera at visual decisions and program receipts. A π0.5 call requests its own RGB frame and joint positions just before inference. Intermediate controls skip both cameras. Repeated reads reuse the frame until the next action, reset or restore.

For a custom ManiSkill agent, pass `defer_render=True` to `ManiSkillWorkerAdapter`. Use `observe()` for the agent image and `native_observation()` for π0.5 in pose mode. Direct adapter calls keep returning images on reset and step by default.

### Sharing camera work

ManiSkill workers in one rollout process can share a frame when their physical states match. Cube workers include the task, seed, controller and body states in the key. Arena forks reuse the first view for matching restored states. If a pose changes within the restore tolerance, the cache key uses the actual restored state. The agent and π0.5 cameras have separate entries. A writable RGB slot always stays with its worker.

- Set `visual_cache_bytes` to zero to disable cross-trajectory reuse. Set it under `options` for DecisionGroups or `options.adapter_options` for Cube. Look for `visual` in `cache.json` or `simulation_resources.visual` in `resource-profile.json`. A coalesced read joined a render in progress.
- Local π0.5 training uses shared RGB slots on Linux. Set `options.shared_rgb` to false for inline frames in DecisionGroups. Remote simulators use inline frames.
- The LIBERO transfer job reuses reset images after verifying the restored state. The reference study keeps eager rendering.

### Inference transport

vLLM and SGLang own their encoder caches. When two replicas have similar estimated latency, the router prefers a replica recently used for the same view and policy. A routing hint never replaces an engine cache lookup or a sampling call. Processor hits and routing counts do not measure encoder hits.

For local vLLM 0.20.2 replicas, set `options.mm_tensor_ipc` to `torch_shm` to share processed CPU tensors with the engine. Each replica needs one rank and enough space in `/dev/shm`. The default is `direct_rpc`. For numerical comparisons, set `options.max_sequences` to 1 on both runs. Batched inference can yield different log probabilities even for repeated requests with identical inputs and seeds.

For Qwen3.5 LoRA on AReaL with SGLang 0.5.10.post1, set `SGLANG_USE_CUDA_IPC_TRANSPORT=1` when the GPU image processor and scheduler run on the same host. The rollout launcher passes through `SGLANG_MM_FEATURE_CACHE_MB` (128 MiB transport pool) and `SGLANG_VLM_CACHE_SIZE_MB` (256 MiB encoder cache). CUDA IPC avoids staging GPU features through host memory. OpenAI image requests still carry the original JPEG.

## Try branching in Python

Save two agent histories over the same physical state. Pinning one branch keeps its parent alive when the other branch is collected.

```python
from tempfile import TemporaryDirectory
from roboareal.states import StateStore

with TemporaryDirectory() as root:
    states = StateStore(root, dedup=True)
    scene = dict(contract="demo-v1", physical={"qpos": [0.2]}, tools={}, rng={})
    start = states.save(**scene, node="ready", context=[])
    left = states.save(**scene, node="plan", context=["left"], parent=start)
    right = states.save(**scene, node="plan", context=["right"], parent=start)
    with states.pin(left):
        states.collect(retain=[])
        assert states.load(left)["parent"] == start
        assert not states.path(right).exists()
```

Collect only when writers are idle. For a real branch, capture controller state, tools, randomness and agent context at the same decision boundary.

## Workers

Merge this example into an [agent job](integration.md). Give each simulator a compatible Python environment and reserve its standby device before enabling failover.

```yaml
render_gpus: [2, 3]
options:
  workers_per_gpu: 1
  simulator_recovery: {interval: 3, max_restarts: 1}
agent:
  command: [python, -m, lab.agent]
  tasks: [{seed: 7}, {seed: 8}]
  environment: lab.simulator:environment
  setup: lab.tools:setup
  reward: lab.scoring:grade
  workers:
    - python: /opt/sim/bin/python
      root: /srv/lab
      transport: msgpack
      standby: {gpu: 4}
    - python: /opt/sim/bin/python
      root: /srv/lab
      transport: msgpack
      standby: {gpu: 5}
```

## Isaac Lab and RoboTwin

Use these workers with the [command agent](integration.md). Keep each SDK in its own Python 3.11+ environment. The trainer needs neither SDK. Start with one worker per GPU, without snapshot recovery or transition caching.

Merge this block into your training job. Replace the agent command and paths with your own. `workers[].root` is the directory containing the `roboareal` package on the worker host.

```yaml
render_gpus: [2]
options: {workers_per_gpu: 1}
agent:
  command: [python, -m, lab.agent]
  setup: roboareal.simulation.robot:setup
  reward: roboareal.simulation.robot:reward
  environment: roboareal.simulation.isaaclab:IsaacLab
  tasks: [{task: Isaac-Cartpole-Direct-v0, seed: 7}]
  workers:
    - {python: /opt/isaaclab/bin/python, root: /srv/RoboAReaL, timeout: 300}
```

Call `observe_robot` with `{}` to read the cached observation. Send `step_robot` a matrix of 1–32 actions, for example `{"actions": [[0.1], [-0.1]]}` for Cartpole. Each row must have `action_dim` numbers. A chunk stops at termination or timeout. The result includes the chunk reward, cumulative `episode_return`, step count, `terminated` and `truncated`. The trainer uses the cumulative return. Images travel as named JPEGs through the gateway.

**Isaac Lab** uses one GPU world per process. Choose one registered task with a flat continuous action space per job. A trusted `module:Task-ID` imports a custom registration after Kit starts. Install task assets on the worker. Set `ISAACLAB_EXPERIENCE` in the worker environment if Kit needs a custom experience file. Only the policy observation is exported. For vision, set `enable_cameras: true` in the task and expose HWC uint8 RGB or RGBA tensors with Pillow installed. Isaac Lab resets finished worlds inside `step`, so terminal replies omit the next world's observation.

**RoboTwin 2.0** needs a checkout with assets, its simulator dependencies, PyYAML and Pillow. Replace the last three agent fields above with the following.

```yaml
  environment: roboareal.simulation.robotwin:RoboTwin
  tasks: [{task: adjust_bottle, seed: 0, profile: demo_clean, cameras: [head_camera]}]
  workers:
    - {python: /srv/bin/twin-python, root: /srv/RoboAReaL, timeout: 300}
```

RoboTwin resolves assets relative to its checkout. Make `/srv/bin/twin-python` an executable wrapper like this one.

```sh
#!/bin/sh
cd /srv/RoboTwin || exit 1
exec /opt/robotwin/bin/python "$@"
```

Send absolute joint and gripper targets in the order returned by `qpos`. The worker reads cameras once after each chunk. Choose `head_camera`, `left_camera`, `right_camera` or `cameras: []` for joint state only. A successful task earns 1. A step-limit timeout earns 0. Use validated seeds for the selected task and profile. Failed resets surface as errors so the worker never substitutes another seed.

## Recovery

If a reply is lost after a motion, the worker retires. A fresh worker restores a snapshot and checks replies while replaying accepted actions. It executes the uncertain action only after the checks pass. The agent and policy stay in their original session.

A managed environment must declare level 2, the `snapshot`, `restore`, `migrate`, `controller_state`, `rng` and `pending_ops` features and `metadata.isolated_replay=true`. Only use this flag for a disposable simulator whose state and observations can be reproduced exactly, with no effects outside its process. The LIBERO adapter implements this contract. Never set this flag on hardware or on a service that can move hardware.

## LIBERO replay

To collect a workload, run the [local bowl transfer recipe](benchmarks.md#held-out-success) after setting up the worker. To preview the plans without installing LIBERO, skip to [Build and compare](#build-and-compare).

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

The launcher sets the LIBERO import path, asset paths, CPU thread limits and cache locations only for its children. Keep the source tree at the same path. To use Mesa on a CPU-only machine, add `--software-egl` to the `prepare_worker` command and use device 0. For a remote worker that never reads a demonstration, omit `--data` there. The controller still needs access to the HDF5 files, h5py and MessagePack. Model training uses its own [training environment](training.md#runtime-environments).

### Build and compare

The ordinary native build needs a C++17 compiler, Python headers and pybind11. It links the MuJoCo library from this interpreter, without replacing the system library. Rebuild after updating the interpreter, wheel or native sources. Compilation is explicit and happens before any workers start.

```bash
# Set LIBERO_PYTHON and LIBERO_DATA first if using an existing environment.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$LIBERO_PYTHON" -m pip install pybind11
"$LIBERO_PYTHON" -m recipes.libero.native.build
"$LIBERO_PYTHON" -m recipes.libero.native.check
```

If fused OSC rejects its first feedback sample, check which BLAS kernels NumPy and SciPy selected with `OPENBLAS_VERBOSE=2`. Different kernels can round the same matrix product differently. Set `OPENBLAS_CORETYPE` to a kernel supported by both libraries and all simulator CPUs, then repeat the comparison on each host. Keep the byte-for-byte check enabled.

Preview job definitions from a checkout without simulator dependencies or recorded decisions.

```bash
python -m recipes.libero.execution_study runs/plans --plans-only --arms reference fused integrated
```

For an actual replay, set `RUN` to your local LIBERO transfer training directory or exported `choices.json`. Use the same dataset and simulator assets. Choose a free rendering device and a fresh output path.

```bash
"$LIBERO_PYTHON" -m recipes.libero.execution_study runs/libero-check \
  --source "$RUN" --data "$LIBERO_DATA" --gpus 0 --groups 2 --repeats 1 \
  --arms reference fused integrated --layout recorded
```

Use `--layout singles` if your export lacks recorded program lengths. To test without compiling the extension, skip the build and native check and use `--arms reference python`. For [throughput measurements](benchmarks.md#libero-replay), remove the group limit and use `--repeats 2` to reverse the order on the second pass.
