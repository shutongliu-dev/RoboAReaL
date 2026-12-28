# Extending RoboAReaL

Start with the [contribution checks](../.github/CONTRIBUTING.md). Use the [scripted agent](../examples/blackbox_agent/minimal_agent.py) to exercise a new tool without a model or GPU.

## Dependencies

Keep session, state, resource and scheduling primitives usable with standard-library Python. Load simulator dependencies inside environment adapters and agent SDKs in the external process. Use [areal_bridge.py](../roboareal/areal_bridge.py) for AReaL integration and [publication.py](../roboareal/backends/publication.py) for serving updates.

## Add a simulator adapter

Register a factory with `gateway.environments.register(profile, factory)`. Return a fresh adapter for each session. The gateway calls `reset` under the session lock.

| Interface | Responsibility |
| --- | --- |
| `contract`, `capabilities` | Identify the simulator version and declare supported features. |
| `reset(seed, options=None)`, `observe()`, `step(action)` | Return observation dictionaries. |
| `snapshot()`, `restore(state)` | Save JSON-safe state and verify compatibility on restore. Advertise these only when implemented. |
| `close()` | Release the environment and worker resources. |

See [Goal2D](../examples/blackbox_agent/goal_env.py) for a minimal example and [ManiSkill](../recipes/rua/env_adapter.py) for a separate worker.

## Tools and scheduling

Register `gateway.tools.register_local(name, handler, resources={"env": 1})`. The handler receives `(arguments, context)` with `context.session_id`. Use `register_http` for remote JSON tools and expose them through [REST or MCP](integration.md#rest-and-mcp).

Set capacities with `gateway.attach_scheduler({"env": 2})`. The [scheduler](../roboareal/scheduling.py) matches integer demands to available capacity. Use `state_key` for locality. Preserve queue and service timings in `ScheduledRecord` when changing priorities or batching.

## State and recovery

Take snapshots between decisions when tools have finished. Add each new stream to `StateBundle` and check support during capability negotiation. Test that two branches can evolve independently after restoring the same parent. Include a failure case with an incompatible contract. See [state reuse and worker recovery](simulation.md#recovery).

## Policy publication

For in-place full-weight updates, retire the old alias with `ReplicaPool.retire(alias, digest, timeout=...)` and wait for active leases before mutating weights. Gate recorder requests with `registry/updating.json` until the new binding, `active.json` and router admission agree. LoRA can keep older aliases live.

Test publication while a request is in flight. Verify that the recorded alias and digest match the weights used for generation.
