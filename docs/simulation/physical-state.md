# Saving, branching and transferring decisions

A simulator can expose identical positions and velocities and still give a different reward on the next contact. Verify a continuation before relying on a state shortcut. Checkpoint the complete **decision**, including the agent context, tool state, controller, observation history, RNG, policy revision and lineage.

## Pick a recovery contract

| Source | Safe work to schedule |
|---|---|
| External process with no hooks | Start a fresh episode. Keep all calls for an episode on its admitted policy. |
| Observable tools and model requests | Schedule those calls and record their results. Replay a fresh episode after an unrecoverable failure. |
| Checkpointable agent and environment | Save and resume at quiescent decisions. Fork only if the environment and all stateful tools can reproduce the transition. |

An agent owns the serialization of its context and RNG. The gateway cannot infer hidden memory from OpenAI messages. `gateway.negotiate(...)` lists eligible optimizations. A caller that requests a complete checkpoint must supply all agent layers even after successful negotiation. A simulator that rebuilds by replaying controls can offer fork semantics without a speedup from physical prefix reuse.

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

## A checkpointable session

Register the adapter once per profile. Each call to `make_env` must return a separate environment or an exclusive, independently releasable lease. For borrowed environments the pool owner remains responsible for shutting down the processes. Stateful tool callbacks take a **session ID**, so each branch can own independent memory.

```python
from roboareal.resource_plane import ResourceGateway
from roboareal.states import StateStore

gateway = ResourceGateway("run/gateway", state_store=StateStore("run/states", dedup="pages"))
gateway.environments.register("robot", make_env)
gateway.tools.register_local(
    "motion", call_motion, kind="motion",
    snapshot_state=controller.snapshot,          # snapshot(session_id) -> JSON
    restore_state=controller.restore,            # restore(session_id, value)
)
session = gateway.open_agent_session("worker", session_id="episode-18", policy=binding)
sid = session.session_id
env_id, obs = gateway.open_environment("robot", session.owner, seed=18, parent_agent=sid)
decision = gateway.negotiate(agent_offer, environment_session=env_id)
if decision.supports("fork"):
    handle = gateway.snapshot(
        sid, complete=True, agent_context=agent.export_context(),
        controller_state=agent.controller_state(), rng=agent.rng_state(),
        observations=agent.observation_refs(), tool_state={"pending": []},
        pending_ops=agent.pending_operations(),
    )
    child, current = gateway.fork(sid, "episode-18-b", complete=True, rng=branch_rng)
    child_state = gateway.virtualizer.load(child.state_key)
    # Populate a separate agent from child_state before asking it to act.
    child_agent = make_agent_from_state(child_state)
```

A complete, runnable example is [the four-process probe](../../recipes/rua/lineage_bench.py). It compares decisions before and after two recursive forks, then transfers a branch to a fourth process. The probe uses a scripted controller to hold the actions fixed.

- Quiesce your own remote work. In-process gateway calls are counted from queue admission through completion. A timed-out caller can leave a robot action running. A snapshot or finalization during that interval raises `SessionError`. Wait for a confirmed outcome before trying again.
- For a rollback, `bundle = gateway.restore(sid, key)` restores the environment, gateway tool callbacks, and the saved reward ledger. Restore your agent from the returned context, RNG, tool, controller and observation layers before the next decision. A failed restore that may have mutated the environment invalidates the session.
- Forking starts a fresh reward interval and links the first new node to the parent key. The parent keeps its earned rewards. Choose an independent policy RNG stream when sampling siblings. The simulator RNG remains unchanged. Training adapters decide which suffix tokens to supervise. Creating a branch does not change the optimizer or compute its advantage.
- Call `gateway.finalize_session(sid)` to close branches and release environments. Call `gateway.close()` in a `finally` block after stopping new admissions. The owner of a shared scheduler closes it after its borrowers.
- The trusted HTTP administration interface exposes `POST /v1/sessions/{sid}/state/{snapshot,restore,fork}`. A scoped agent tool client cannot call these endpoints, alter rewards or choose a different session. Bind the administrative service to loopback.

## Incremental transfer

```python
# Two StateStore instances on the two ends of your transport
with destination.pin(previous):
    pages = destination.page_ids([previous])
    wire = source.export(key, known=[previous], known_pages=pages)
    destination.ingest(key, wire)
```

The first transfer uses `known_pages=()`. `dedup="pages"` puts large fields and each history image into separately compressed, immutable 64 KiB segments. Short fields remain inline. Identical segments are written once. The envelope carries any missing ancestors and a single copy of each missing page. It verifies page hashes, transfer size, ancestry, environment contract and the original logical digest before publishing a leaf. Older whole-state and whole-physical-blob stores remain readable. Omitting `known_pages` uses the legacy zlib envelope.

For trusted transport across machines, send the envelope as bytes, return the expected key via the control channel, and independently provision the same environment version, task assets, tool callbacks and policy binding on the receiver. A checksum detects corruption. It does not authenticate an untrusted peer. Use one owner per store for collection. `collect(retain)` keeps retained roots, their ancestors and pinned states. Avoid a concurrent sweep by a separate process.

For complete gateway migration, use the same session ID, owner, environment profile and policy binding at the destination. Import the key before `gateway.restore`. A stored payload does not move a process, license or live network connection. The local receiver must have all assets.

## ManiSkill

The native worker writes back the exposed state vector and RNG. On the tested contact fixture this is an approximate optimization. The gateway advertises only resource observation in this mode. For strict CPU replay, select `ManiSkillWorkerAdapter(..., verified_replay=True)` or set `options.verified_replay` to `true` with `options.physics` set to `"cpu"` in a decision recipe. Native snapshots are incompatible with this profile. The simulator rebuilds the scene, executes the recorded low-level controls, and checks the physical state, reward, elapsed steps and RNG before returning. An unexpected terminal node or digest mismatch stops the branch. This mode saves agent queries, while retaining the cost of physics replay.
