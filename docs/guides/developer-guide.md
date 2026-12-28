# Developer guide: extending the agent-agnostic runtime

## Dependency rules

- `roboareal/{capabilities,physical_state,sessions,resource_plane,resource_http,scheduling,blackbox}.py`
  are stdlib-only. Importing them must not load `areal`, `torch`, `vllm`,
  `uni_robot_agent` or `recipes`.
- Optional upstream integrations live in [areal_bridge.py](../../roboareal/areal_bridge.py),
  [backends/publication.py](../../roboareal/backends/publication.py) and
  [trainer/scaling.py](../../roboareal/trainer/scaling.py).
- `recipes/` may import core and third-party agent/SDK code; core must never
  import recipes or agent-specific packages.
- A model/inference dependency belongs to an inference adapter; a simulator
  dependency belongs to an environment adapter; agent SDKs belong to the external
  process or an example launcher.

## Add a simulator adapter

Implement a small object with:

```python
class MyEnvAdapter:
    contract = {"sim": "mujoco", "version": 1}                 # JSON contract
    capabilities = CapabilityOffer(level=2, features={...})   # honest feature set
    def reset(self, seed, options=None): ...                  # return observation dict
    def observe(self): ...                                    # JSON + optional image base64
    def step(self, action): ...                               # observation dict
    def snapshot(self): ...                                   # JSON-safe environment state
    def restore(self, state): ...                             # verify and restore
    def close(self): ...
```

Register a factory with `gateway.environments.register(profile, factory)`; the
factory must return a fresh adapter per session. Do not call `reset` in the
factory: `EnvironmentProxy.open` calls it under the session lock. An adapter
that cannot snapshot/restore must declare fewer features; negotiation downgrades
to Level 1/0 automatically. `recipes/rua/env_adapter.py` is a real ManiSkill
worker adapter; `examples/blackbox_agent/goal_env.py` is a tiny test environment.

## Add a tool transport

`ToolSpec` carries a callable handler and generic resource demand. Use
`gateway.tools.register_local(name, handler, resources={...})` or
`register_http(name, url, ...)`. HTTP tools are plain POST JSON; an MCP endpoint
can be added as a transport adapter without changing the scheduler or session
model. Handlers receive `(arguments, context)` where context has `session_id`.
Never interpret agent semantics in the scheduler; use `ResourceDescriptor`,
`ToolSpec.resources`, session/state ids and dependencies.

## Extend scheduling

`PhysicalAwareScheduler` is isolated in [scheduling.py](../../roboareal/scheduling.py).
Resources are generic integer capacities. To add a resource class, add capacity
and a tool demand; no core code needs a new branch. To add locality, supply
`state_key` and optionally `pin_state=True`. For a new priority rule, change
`_score`; for a new batching policy, use `DynamicBatcher` or a custom batch
key. Keep wait/service timings on every `ScheduledRecord` so reports can compute
P50/P95/P99. `ResourceGateway.attach_scheduler(capacity)` is the live wiring.

## Extend state virtualization

- Keep `StateBundle` layers explicit. A new stream (e.g. video buffers, RNG
  workers) must be added as a named layer and checked by
  `CapabilityNegotiation`; never silently ignore it.
- `StateStore` schema 1 frames remain backward compatible; optional fields
  (`controller`, `pending_ops`, `observations`, ...) are added only when passed.
- Snapshot only at quiescent boundaries: no pending async tool operations and no
  terminal physical state. For stateful tools, capture tool state in the same
  bundle as the environment; fork must give each session its own environment.
- Restore must validate the contract, verify a physical checksum where
  available, and reject incomplete Level 2 bundles rather than pretending to
  recover an opaque agent.

## Policy-version changes

For full-weight in-place serving, use the router retirement fence:

1. `ReplicaPool.retire(alias, digest, timeout=...)` marks an alias unusable for
   new leases and blocks until active leases finish.
2. During publication, `registry/updating.json` gates recorder requests; only
   the active binding is accepted for full weights.
3. Commit the binding, `active.json`, router admission and remove the gate.
Never call `actor.update_weights` while old full-weight leases can start.
LoRA retains old aliases by design; do not apply the full-weight fence to LoRA.

## Tests and probes

```bash
# pure Python / CPU
python -m unittest discover -s tests -q

# AReaL compatibility probe on the H100
PYTHONPATH="$PWD:$PYTHONPATH" \
  python -m roboareal.areal_bridge

# Local HTTP gateway and a separate scripted agent process
python -m examples.blackbox_agent.run_qwen_code_mcp --env goal2d --agent minimal --output runs/agent-demo
```

New tests for this layer live in
[tests/test_agent_architecture.py](../../tests/test_agent_architecture.py). Keep the
core tests library-free where possible; use `skipUnless` for optional torch/areal.
