"""Run ManiSkill tasks and manage snapshots across simulator workers."""

import asyncio
from contextlib import AsyncExitStack
import hashlib
import math
import sys
import tempfile
from pathlib import Path
import time

from roboareal.backends.worker import SimulatorWorker, worker_command
from roboareal.execution import ExecutionDAG
from roboareal.elastic import ElasticFleet, RecoverableSimulator
from roboareal.reuse import PrefixCache
from roboareal.states import StateStore

TASKS = ("PushCube-v1", "PullCube-v1")
PYTHON = sys.executable


async def fixture(worker, task, seed, stage, store=None):
    """Controlled setup only. No simulator object/goal coordinates enter the prompt."""
    initial = await worker.exchange(dict(op="reset", task=task, seed=seed))
    anchor = initial["fixture"]
    context, tools = [], {"pending": False, "aperture": "closed"}
    parent = None
    result = {}
    for i, (height, steps, name) in enumerate(((0.125, 11, "hover"), (0, 10, "contact_ready"))):
        target = [*anchor[:2], anchor[2] + height]
        step = await worker.exchange(dict(op="execute", target=target, speed=0.85, steps=steps))
        if step["terminal"]:
            raise ValueError("Fixture unexpectedly terminated")
        context.append({"tool": name, "ok": True})
        tools["last_command"] = name
        tools["tcp"] = step["tcp"]
        if store is not None:
            state = await worker.exchange({"op": "snapshot"})
            parent = store.save(
                **state, node=name, context=context, tools=tools, rng={"policy_seed": seed}, parent=parent
            )
            result[name] = parent
        if stage == name:
            break
    return result, tools, context, initial


async def compile_tool(action):
    # Finite, sandbox-free CaP primitives. No arbitrary code is evaluated.
    return {"A": (1.0, 0.0), "B": (-1.0, 0.0), "C": (0.0, -1.0)}.get(action, (0.0, 0.0))


async def plan_motion(direction, tcp):
    dx, dz = direction
    goal = list(tcp)
    goal[0] += 0.21 * dx
    if dz:
        goal[2] = 0.03
    distance = math.dist(tcp, goal)
    return dict(
        op="execute",
        target=goal,
        speed=0.85 if dz else 0.52,
        steps=min(20, max(2, math.ceil(distance / 0.012))),
    )  # bounded Cartesian stroke


def restored_view_key(key, ack):
    # A restore can pass tolerance yet change a pose by a few bits.
    return key if ack.get("max_abs") == 0.0 else ack.get("view_key")


class Arena:
    def __init__(self, root, args, *, adaptive=True):
        self.root, self.args = Path(root), args
        self.root.mkdir(exist_ok=True, parents=True)
        self.store = StateStore(
            getattr(args, "state_root", self.root / "states"), dedup=getattr(args, "dedup", False)
        )
        self.stack = AsyncExitStack()
        self.headless = bool(getattr(args, "cpu_workers", None))
        self.nodes = getattr(args, "nodes", None) or [
            dict(host=args.worker_host, root=args.worker_root, python=args.maniskill_python, gpu=gpu)
            for gpu in args.render_gpus
        ]
        n = len(self.nodes)
        self.devices = [f"gpu:{node.get('host') or 'local'}:{node['gpu']}" for node in self.nodes]
        if not n or any(node.get("host") and not node.get("root") for node in self.nodes):
            raise ValueError("Remote workers require a checkout path")
        if self.headless:
            self.devices = [f"cpu-worker:{i}" for i in range(n)]
        self.visual = PrefixCache(getattr(args, "visual_cache", 0))
        self.retries = getattr(args, "sim_retries", 0)
        self.capacity = dict(physics=n, render=n, observe_state=n, vlm=n, cap=n, motion=n, transfer=n, vla=1)
        self.binary = getattr(args, "binary", False)
        self.shared = getattr(args, "shared_rgb", False)
        if self.shared and (not getattr(args, "pose", False) or any(n.get("host") for n in self.nodes)):
            raise ValueError("Shared RGB requires colocated pose workers")
        self.vla = None
        for device in self.devices:
            self.capacity[device] = 1
        self.graph = ExecutionDAG(self.capacity, trace=self.root / "events.jsonl", adaptive=adaptive)
        self.indices = {}

    async def __aenter__(self):
        try:
            workers = []
            if self.shared:
                self.rgb_dir = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir="/dev/shm")))
            for i, node in enumerate(self.nodes):
                command = worker_command(
                    node.get("python", self.args.maniskill_python),
                    node.get("root") or Path(__file__).resolve().parents[2],
                    "recipes.rua.worker",
                    gpu="" if self.headless else node["gpu"],
                    host=node.get("host"),
                    arguments=(["--cpu"] if getattr(self.args, "physics", "cuda") == "cpu" else [])
                    + (["--verified-replay"] if getattr(self.args, "verified_replay", False) else [])
                    + (["--headless"] if self.headless else [])
                    + (["--pose"] if getattr(self.args, "pose", False) else [])
                    + (["--binary"] if self.binary else [])
                    + (["--rgb-dir", self.rgb_dir, "--slot", i] if self.shared else []),
                )
                worker = SimulatorWorker(
                    command, self.root / f"worker-{i}.log", self.args.episode_timeout, binary=self.binary
                )
                if self.retries:
                    worker = RecoverableSimulator(worker, retries=self.retries)
                workers.append(await self.stack.enter_async_context(worker))
            self.fleet = ElasticFleet(workers)
            return self
        except BaseException:
            await self.stack.aclose()
            raise

    async def __aexit__(self, *exc):
        await self.stack.aclose()

    async def connect_pi05(self, *, python, gpu, source, checkpoint):
        if not getattr(self.args, "pose", False):
            raise ValueError("The ManiSkill PI05 checkpoint requires pd_ee_delta_pose")
        command = worker_command(
            python,
            Path(__file__).resolve().parents[2],
            "recipes.rua.pi05",
            gpu=gpu,
            arguments=["--source", source, "--checkpoint", checkpoint]
            + (["--rgb-dir", self.rgb_dir] if self.shared else []),
        )
        self.vla = await self.stack.enter_async_context(SimulatorWorker(command, self.root / "pi05.log", 240))
        await self.vla.exchange(dict(op="ping"))

    def stream(self, seeds, depth, *, order=None):
        from roboareal.preparation import Lookahead

        async def prepare(pair):
            task, seed = pair
            async with self.fleet.lease(None) as (slot, worker):
                stream.mark_running(pair, slot)
                nodes, *_ = await fixture(worker, task, seed, "contact_ready", self.store)
                self.indices.update({f"{task}/{seed}/{stage}": k for stage, k in nodes.items()})
                return nodes

        keys = [(task, s) for task in TASKS for s in seeds]
        stream = Lookahead(keys, prepare, depth, order=order).start()
        self.stack.push_async_callback(stream.close)
        return stream

    async def build(self, seeds):
        # Compile a small bank of decisions; both nodes share one physical execution.
        for task in TASKS:
            for start in range(0, len(seeds), len(self.fleet.workers)):
                part = seeds[start : start + len(self.fleet.workers)]
                results = await asyncio.gather(
                    *(
                        fixture(w, task, s, "contact_ready", self.store)
                        for w, s in zip(self.fleet.workers, part)
                    )
                )
                for seed, (nodes, _, _, _) in zip(part, results):
                    for stage, key in nodes.items():
                        self.indices[f"{task}/{seed}/{stage}"] = key
        return self.indices

    async def branch(
        self, state, identity, seed, policy, *, fork=True, required=None, horizon=2, capture=False
    ):
        if self.headless and not getattr(policy, "state_only", False):
            raise ValueError("This policy needs rendered images")
        key = self.indices[state]
        task, reset_seed, stage = state.split("/")
        fork = fork and self.store.allowed(key)
        graph = self.graph
        start = time.monotonic()
        async with self.fleet.lease(
            key, migration_s=graph.estimate("transfer"), adaptive=graph.adaptive, required=required
        ) as (i, w):

            async def run(worker, generation):
                attempt = f"{identity}-retry{generation}" if generation else identity
                if generation:
                    self.fleet.resident.pop(i, None)
                try:
                    return await self._execute(
                        state,
                        attempt,
                        seed,
                        policy,
                        horizon,
                        capture,
                        i,
                        worker,
                        key,
                        task,
                        reset_seed,
                        stage,
                        fork,
                        start,
                    )
                except BaseException:
                    # Drop only this attempt's graph and never reuse partial receipts.
                    try:
                        await graph.drain(attempt + "/")
                    except BaseException:
                        pass
                    raise

            if isinstance(w, RecoverableSimulator):
                return await w.attempt(run, recoverable=fork)
            return await run(w, 0)

    async def observe(self, w, key, first, *, view="agent"):
        async def render():
            return await w.exchange(dict(op="render", view=view))

        # A native shared-memory slot belongs to one worker and can be overwritten.
        if not self.visual.budget or not first or key is None or (view == "native" and self.shared):
            return await render()
        from copy import deepcopy

        field = "image" if view == "agent" else "base"
        obs = await self.visual.get((key, view), render, lambda v: len(v[field]) + 256)
        return deepcopy(obs)

    async def _execute(
        self, state, identity, seed, policy, horizon, capture, i, w, key, task, reset_seed, stage, fork, start
    ):
        graph = self.graph
        slot = self.devices[i]

        def submit(suffix, kind, fn, deps=(), hardware=False):
            resources = {kind: 1}
            if hardware:
                resources[slot] = 1
            name = identity + "/" + suffix
            graph.submit(name, kind, fn, depends=deps, resources=resources, worker=i)
            return name

        async def load():
            if fork:
                frame, ack = await self.store.restore(
                    w, key, branch_seed=seed, cached=self.fleet.resident.get(i) == key
                )
                self.fleet.resident[i] = key
                return frame["tools"], frame["context"], ack
            stored = self.store.load(key)
            _, tools, context, initial = await fixture(
                w, task, int(reset_seed), stored["tools"].get("origin", stage)
            )
            for cmd in stored["tools"].get("commands", []):
                replay = await w.exchange(cmd)
                if replay["terminal"]:
                    raise ValueError("Replayed prefix became terminal before the decision")
            if "commands" in stored["tools"]:
                tools, context = stored["tools"], stored["context"]
                tools["tcp"] = replay["tcp"]
            return tools, context, initial

        previous = submit("restore", "transfer" if fork else "physics", load, hardware=True)
        tools, context, ack = await graph.tasks[previous]
        if hasattr(policy, "run_episode"):
            return await policy.run_episode(
                self, state, identity, seed, capture, i, w, submit, previous, tools, context, ack, start, fork
            )
        actions, traces, images, decisions = [], [], [], []
        parent = key
        view_key = restored_view_key(key, ack)
        state_only = getattr(policy, "state_only", False)
        observation = "observe_state" if state_only else "render"
        for t in range(horizon):

            async def render(_):
                if state_only:
                    return await w.exchange(dict(op=observation))
                return await self.observe(w, view_key, fork and t == 0)

            async def decide(obs):
                if not state_only:
                    images.append(hashlib.sha256(obs["image"].encode()).hexdigest())
                return await policy(identity, seed + t, t, obs, context)

            async def compile_action(reply):
                return await compile_tool(reply[0])

            async def planning(direction, obs):
                return await plan_motion(direction, obs["tcp"])

            async def execute(cmd):
                return await w.exchange(cmd)

            obs = submit(f"{t}/{observation}", observation, render, [previous], True)
            decision = submit(f"{t}/decide", getattr(policy, "resource", "vlm"), decide, [obs])
            selected, trace = await graph.tasks[decision]
            if selected == "D" and self.vla is not None:

                async def native_view(_):
                    return await self.observe(w, view_key, fork and t == 0, view="native")

                async def predict(observation):
                    return await self.vla.exchange(dict(op="infer", seed=seed + t, observation=observation))

                camera = submit(f"{t}/native", "render", native_view, [decision], True)
                plan = submit(f"{t}/pi05", "vla", predict, [camera])
            else:
                action = submit(f"{t}/compile", "cap", compile_action, [decision])
                plan = submit(f"{t}/plan", "motion", planning, [action, obs])
            previous = submit(f"{t}/execute", "physics", execute, [plan], True)
            outcome = await graph.tasks[previous]
            actions.append(selected)
            traces.append(trace)
            context.append(
                {
                    "tool": selected,
                    "ok": selected in ("A", "B", "C") or (selected == "D" and self.vla is not None),
                }
            )
            tools.update(tcp=outcome["tcp"], last_command=selected)
            if outcome["terminal"]:
                break
            if capture:
                tools.setdefault("origin", stage)
                tools.setdefault("commands", []).append(graph.tasks[plan].result())

                async def checkpoint(_):
                    return await w.exchange({"op": "snapshot"})

                previous = submit(f"{t}/snapshot", "transfer", checkpoint, [previous], True)
                snapshot = await graph.tasks[previous]
                parent = self.store.save(
                    **snapshot,
                    node=f"{identity}-{t}",
                    context=context,
                    tools=tools,
                    rng={"policy_seed": seed + t + 1},
                    parent=parent,
                )
                label = f"{task}/{reset_seed}/{parent}"
                self.indices[label] = parent
                decisions.append(label)
        return dict(
            identity=identity,
            case=state,
            state_key=key,
            worker=i,
            host=ack["host"],
            pid=ack["pid"],
            pci=ack["pci"],
            restore_error=ack.get("max_abs"),
            turns=traces,
            context=context,
            tools=tools,
            actions=actions,
            task_success=outcome["success"],
            decisions=decisions,
            fork=fork,
            restore_strategy=ack.get("strategy", "replay" if not fork else "native"),
            replayed_steps=ack.get("replayed_steps") if fork else None,
            reward=float(outcome["success"]),
            dense=outcome["reward"],
            elapsed=outcome["elapsed"],
            image_digests=images,
            seconds=time.monotonic() - start,
        )
