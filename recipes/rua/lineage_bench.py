"""Exercise two-level gateway forks and delta migration in real ManiSkill processes.

The controller is an explicit, deterministic control sequence, not a learned
policy. Never interpret the probes as task success or a model evaluation.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile
import time

from roboareal.backends.publication import store_json
from roboareal.capabilities import CapabilityOffer
from roboareal.metrics import percentiles
from roboareal.resource_plane import ResourceGateway
from roboareal.states import StateStore, digest

from .env_adapter import ManiSkillWorkerAdapter

PROFILE = "maniskill"
AGENT = CapabilityOffer(2, frozenset({"agent_context", "controller_state", "rng", "pending_ops"}))


def site(path, pool, tools):
    gw = ResourceGateway(path, state_store=StateStore(path / "states", dedup="pages"))
    gw.environments.register(PROFILE, lambda: next(pool), borrowed=True)

    def move(args, context):
        sid = context["session_id"]
        env_id = gw.sessions.get(sid).metadata["environment_session"]
        result = gw.environments.step(env_id, args)
        tools[sid] = {"moves": tools[sid]["moves"] + 1, "last": args}
        return result

    gw.tools.register_local(
        "move", move, kind="motion", snapshot_state=tools.__getitem__, restore_state=tools.__setitem__
    )
    return gw


def checkpoint(gw, sid, seed, observations):
    return gw.snapshot(
        sid,
        complete=True,
        agent_context={"moves": len(observations) - 1},
        observations=[obs["image"] for obs in observations],
        tool_state={"pending": []},
        controller_state={"tcp": observations[-1]["tcp"]},
        rng={"seed": seed},
    ).key


def transfer(source, destination, key, known):
    origin, replica = source.virtualizer, destination.virtualizer
    before = time.perf_counter_ns()
    pages = replica.store.page_ids(known)
    wire = origin.migrate_export(key, known=known, known_pages=pages)
    replica.migrate_ingest(key, wire)
    elapsed = (time.perf_counter_ns() - before) / 1e6
    if replica.store.load(key) != origin.store.load(key):
        raise RuntimeError("Destination state differs")
    return dict(
        payload_bytes=len(wire),
        full_bytes=len(origin.migrate_export(key, known_pages=[])),
        advertised_pages=len(pages),
        local_transfer_ms=elapsed,
    )


def probe(root, workers, task, sign, seed):
    with ExitStack() as stack:
        tools = {"root": {"moves": 0}}
        copied = {}
        a = site(root / "origin", iter(workers[:3]), tools)
        stack.callback(a.close)
        b = site(root / "receiver", iter(workers[3:]), copied)
        stack.callback(b.close)
        a.open_agent_session("robot", session_id="root", capabilities=AGENT.to_dict())
        env, first = a.open_environment(
            PROFILE, "robot", seed=seed, options=dict(task=task), parent_agent="root"
        )
        caps = a.negotiate(AGENT, environment_session=env)
        if caps.level != 2 or not caps.supports("fork") or caps.supports("prefix-reuse"):
            raise RuntimeError("Bad capabilities for control replay")
        x, y, z = first["fixture"]
        high = dict(target=[x, y, z + 0.125], speed=0.85, steps=11)
        low = dict(target=[x, y, z], speed=0.85, steps=10)
        hover = a.call_tool("move", high, session_id="root")
        a.reward("root", 0.5)
        root_key = checkpoint(a, "root", seed, [first, hover])
        first_wire = transfer(a, b, root_key, [])
        child, seen = a.fork("root", "child", complete=True)
        if seen["image"] != hover["image"] or tools["child"] != tools["root"]:
            raise RuntimeError("First fork lost robot or tool state")
        lowered = a.call_tool("move", low, session_id="child")
        child_key = checkpoint(a, "child", seed, [first, hover, lowered])
        leaf, seen = a.fork("child", "leaf", complete=True)
        if seen["image"] != lowered["image"] or tools["leaf"] != tools["child"]:
            raise RuntimeError("Second fork lost robot or tool state")
        if a.virtualizer.load(leaf.state_key).parent != child_key:
            raise RuntimeError("Lineage was lost")
        second_wire = transfer(a, b, child_key, [root_key])
        b.open_agent_session("robot", session_id="child", capabilities=AGENT.to_dict())
        state = b.restore("child", child_key)
        if (
            len(state.observations) != 3
            or state.controller_state["tcp"] != lowered["tcp"]
            or copied["child"] != tools["child"]
            or state.rng != {"seed": seed}
        ):
            raise RuntimeError("Migration lost agent, controller, tool or RNG state")
        original = a.call_tool("move", low, session_id="root")
        if original != lowered:
            raise RuntimeError("Branch differs from live prefix")
        pos = list(lowered["tcp"])
        pos[0] += 0.06 * sign
        motion = dict(target=pos, speed=0.52, steps=5)
        rows = []
        for g, sid in ((a, "root"), (a, "child"), (a, "leaf"), (b, "child")):
            view = g.call_tool("move", motion, session_id=sid)
            env = g.sessions.get(sid).metadata["environment_session"]
            rows.append(digest([g.environments.snapshot(env), view, g.tools.snapshot(sid)]))
        if len(set(rows)) != 1:
            raise RuntimeError("Fork or migration changed the live suffix")
        if a.trajectory("leaf")["rewards"] or b.trajectory("child")["rewards"]:
            raise RuntimeError("An inherited reward leaked into a branch")
        if a.finalize_session("root")["reward"] != 0.5 or b.finalize_session("child")["reward"]:
            raise RuntimeError("Prefix credit was not isolated")
        if a.environments.adapters or b.environments.adapters:
            raise RuntimeError("Orphaned environments")
        return dict(
            task=task,
            seed=seed,
            digest=rows[0],
            continuations=len(rows),
            first=first_wire,
            incremental=second_wire,
        )


def run(args):
    args.output.mkdir(parents=True)
    with ExitStack() as stack:
        workers = []
        for i, gpu in enumerate([args.gpus[0], args.gpus[1], args.gpus[0], args.gpus[1]]):
            env = ManiSkillWorkerAdapter(
                python=args.python,
                root=Path(__file__).resolve().parents[2],
                gpu=gpu,
                log_path=args.output / f"worker-{i}.log",
                verified_replay=True,
            )
            workers.append(env)
            stack.callback(env.close)
        results = []
        for task, sign in [("PushCube-v1", 1), ("PullCube-v1", -1)]:
            for seed in args.seeds:
                with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                    results.append(probe(Path(tmp), workers, task, sign, seed))
                print(task, seed, "four identical continuations", flush=True)

        def size(key):
            return sum(row["incremental"][key] for row in results)

        summary = dict(
            verified_cases=len(results),
            distinct_gpus=len(set(args.gpus)),
            processes=len(workers),
            payload_bytes=size("payload_bytes"),
            standalone_bytes=size("full_bytes"),
            local_transfer_ms=percentiles(r["incremental"]["local_transfer_ms"] for r in results),
            rows=results,
        )
        store_json(args.output / "report.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--gpus", type=int, nargs=2, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(17, 25)))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
