# Reusing physics during a rollout

Two agents may choose the same physical controls from the same state even when their prompts, histories or policies differ. RoboAReaL can simulate that transition once. Each agent still runs its own program, samples its own model responses and earns its own reward.

## Enable reuse

Set the budget in bytes under `options` in an external rollout job. The default is off. It is independent of `reset_cache_bytes`, which controls only the scripted prefix before agent launch.

```json
{
  "reset_cache_bytes": 16777216,
  "transition_cache_bytes": 16777216
}
```

Use a deterministic, disposable simulator with a portable checkpoint at every agent step. The adapter must advertise level 2 with `snapshot`, `restore`, `migrate`, `controller_state`, `rng` and `pending_ops`. Both `metadata.isolated_replay` and `metadata.deterministic_transitions` must be true. These are explicit promises by the adapter author.

* A checkpoint and a nonempty contract must cover everything that affects physics, rendering and the returned observation, including controller caches, RNG, time, contact state and asset versions.
* Actions, snapshots and observations have portable JSON semantics. Pass the actual controls after planning or policy inference. Do not pass a high-level command that still depends on a model, tool history, global RNG or network service inside the simulator.
* `step(action)` returns the complete current observation including any immediate reward and termination flag. `observe()` must reproduce it without changing state. `restore` must verify installation. Do not enable this on hardware or any adapter with effects outside the isolated simulator.

The [LIBERO worker](../../recipes/libero/worker.py) implements these requirements. Opaque agents and ordinary external environments continue to use direct execution by default.

## What is reused

1. The gateway acquires the environment session lock. It hashes the current contract, a fresh full simulator checkpoint and the exact controls. Setup actions have already finished by this point.
2. The first caller performs the action. For a live successor the byte-bounded cache retains a serialized checkpoint and an observation digest. Duplicate requests in flight wait on the same computation. Unrelated keys never wait for the cache's producer lock.
3. A reader restores the successor into its own worker. It checks the restore receipt, hashes a second snapshot and renders a fresh observation to verify the original digest. Divergence fails the attempt. The next command can take any branch from that state.
4. Terminal states cannot be used as new decision points. By default, the cache marks their keys and repeats the terminal motion for every caller. A concurrent terminal request can therefore spend time waiting before it executes. Failed producers leave no cache entry.

The [LIBERO execution path](simulation-execution.md#reuse-and-rendering) can also share terminal results, images and aligned prefixes of a control matrix. An opt-in terminal hit verifies and installs a sealed successor, which refuses further motion. An image hit verifies the checkpoint and reads current non-image fields instead of rendering. These options require additional simulator capabilities and are off by default.

When both `transition_options.share_views` and `transition_options.images` are enabled, an adapter advertising `metadata.state_projection_v1` promises the same physics and non-image fields for `state` and `full` views. A hidden action can then satisfy a later full request. A separate image entry is populated only on demand. The key covers the transition and the installed state. It shares the same LRU and byte budget as the checkpoint.

The cache is process-local and shared across groups and policy versions. It contains no prompts, sampled tokens, training targets or tool state. Training keeps all distinct model calls, behavior versions, advantages and loss masks. Identical control sequences may reduce simulator work without improving the sampling distribution. A replay benchmark alone cannot establish learning gains.

## Read the measurements

`resource-profile.json` reports space, hits, misses, coalesced requests and evictions. Cache lookups include terminal markers. For actual reuse, inspect `physical_transitions` under `roboareal status RUN --summary`. It counts delivered, executed and reused action chunks in completed groups. The per-chunk receipt records the key, cache source, elapsed time, terminal flag and whether a simulator step was skipped. `logical_physics_steps_s` includes controls delivered by restore. Failure recovery can add replay work separately.

## Compare with independent execution

Use a completed LIBERO transfer run or its exported `choices.json`, the [same dataset](../benchmarks/libero-training.md) and a free rendering GPU. This replays only the executed command sequences. The model and agent programs do not run during replay.

```bash
python -m recipes.libero.transition_bench runs/libero-train "$LIBERO_DATA" runs/steps \
  --python "$LIBERO_PYTHON" --gpus 0 --repeats 2
```

All arms start with fresh, equally sized reset caches. Workers persist across groups. The order alternates per group and reverses for the next repeat. The benchmark compares every returned observation, the final simulator snapshot, success and the number of executed controls in the original log. It fails on any discrepancy. Wall time includes session setup, gateway calls, simulation, state verification and teardown. No replay of a failed operation or unexecuted code is fabricated.
