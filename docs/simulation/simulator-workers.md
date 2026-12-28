# Running simulator processes

A project can keep its simulation dependencies in a separate interpreter. Use the same `environment(slot, gpu)` factory for a local object or an isolated process. A process keeps its simulator alive across episodes. The trainer owns the slot, session, tool service and policy binding.

## Configure a worker

Add `workers` and `environment` to the `agent` mapping in the [quickstart](../guides/quickstart.md). The same keywords work with `RoboAReaL(...)`. This example launches two primary slots, each with a separate standby GPU. Standby processes start on demand.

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

* Omit `workers` to import the factory in the controller. With `workers`, only the simulator process imports that factory. Keep simulation-only imports out of the reward and setup modules.
* Use one worker template for all render devices or one entry per device, in order. Additional `workers_per_gpu` replicas repeat that order. The default device comes from `render_gpus`. Set `gpu` to override the index on a worker host. Repeated targets share their device. Reserve capacity for simultaneous replacements if using a shared standby.
* `python` and `root` are paths on the worker. Install RoboAReaL into that interpreter or put both the framework and your project under the import root. The factory receives the physical device number. The child sees a single CUDA device through `CUDA_VISIBLE_DEVICES`, so code inside it normally uses `cuda:0`.
* `transport` defaults to `json`. Install `roboareal[workers]` in both interpreters to enable `msgpack`. The limit is 8 MiB per message. Use JSON-compatible values across both transports. `timeout` is the per-exchange deadline in seconds, including the initial factory call, and defaults to 120.
* Add `host: sim-node` to use an existing noninteractive SSH connection to a Linux host. The process starts over the SSH pipe. Paths and simulator assets must already exist there. The standby inherits the primary configuration, with any supplied fields replaced. A slot alternates between these placements on subsequent recoveries. Without a standby it starts a fresh process on the original target. SSH connectivity does not guarantee hardware or simulator compatibility.
* The example enables [verified recovery](simulator-recovery.md). Omit `simulator_recovery` for environments that cannot support it. An invalid restore, malformed response or project exception fails the attempt. No simulator protocol grants access to arbitrary Python methods.

## Factory contract

Implement `reset(seed, options)`, `observe()`, `step(action)` and `close()`. Return observations as dictionaries. Declare a `contract` and `capabilities` and implement `snapshot()` and `restore(state)` for checkpointable environments. An adapter without a capability declaration receives level 1. The optional `metadata.isolated_replay` flag has stricter requirements. Only declare it on disposable, deterministic simulators.

The [LIBERO example](../../recipes/libero/worker.py) implements the factory. Its [client](../../recipes/libero/env_adapter.py) selects the task and image resolution. For an initial test with a real simulator and no model server, run from a checkout with h5py, MessagePack and access to [LIBERO demonstration data](../benchmarks/libero-training.md).

```bash
python -m recipes.libero.transport_bench "$LIBERO_DATA" runs/rpc \
  --python "$LIBERO_PYTHON" --gpus 0 1
```

The test pairs eight demonstrations on one renderer, compares returned observations and state hashes, then resumes a live contact state on a second renderer. The report stores only digests and counters.

See [reusing physics during a rollout](transition-reuse.md) to share exact simulator transitions across different sessions.

The [LIBERO execution guide](simulation-execution.md) covers split stepping, native MuJoCo components, camera scheduling and matched replay. Only workers advertising the corresponding features accept projected observations, sealed terminal installation or batch rendering. Stage timings travel separately from the observation payload.

An isolated worker can advertise `metadata.bundled_reads=true` if reads are side-effect-free and its state can change only during a request. It must implement `snapshot()` for every returned state, including terminal states. The server samples it after `step`, `restore` and `restore_terminal`. The optional `readback_view()` selects `state` or `progress` for an extra observation after restore. The client serves independent copies of matching reads only while the worker stays at that boundary. It still requests a full observation from the worker whenever needed.

## Inspect worker activity

`simulators/slot-<index>-<generation>.log` contains the command adapter's simulator output. The framework keeps the protocol on a separate descriptor. The `simulator_rpc` field of `resource-profile.json` records calls, failures, transferred bytes, round-trip time and time spent in the factory or environment method. The difference includes scheduling, serialization and transport. The first `open` also includes interpreter startup. These are cumulative service times that may overlap across workers. A transport error can leave the compute time of the failed request unknown.

Use trusted simulator and agent code. Process separation lets Python packages coexist and isolates simulator crashes. The child retains normal operating-system permissions.
