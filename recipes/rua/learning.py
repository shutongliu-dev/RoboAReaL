"""Native AReaL backend with a persistent, loop-owned GPU worker fleet."""
import asyncio
import json
import os
from pathlib import Path
import random
import threading
import time
from urllib.request import Request, urlopen

from roboareal.allocation import Allocator, extension_probability
from roboareal.backends.publication import store_json
from roboareal.execution import profile
from roboareal.conformance import enforce
from .runtime import Arena


class VisionPolicy:
    resource = "vlm"

    def __init__(self, args, traces, binding, *, evaluation=False):
        self.url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        self.alias, self.traces, self.evaluation = binding["alias"], traces, evaluation
        self.hybrid = getattr(args, "pose", False)

    def infer(self, identity, seed, turn, obs, context):
        name = f"ag-{identity}-t{turn}"
        text = ("Control a Panda in this simulation. Move the blue cube onto the red and white circular goal. "
                "World +X is forward. Choose a tool: A sweeps forward (+X), B sweeps backward (-X), "
                "C lowers the fingers to table height. Reply with exactly one letter A, B or C. "
                f"Last tool: {context[-1]['tool']}. Height in meters: {obs['tcp'][2]:.3f}.")
        if self.hybrid:
            text = text.replace("A, B or C", "A, B, C or D").replace(
                "Reply with", "D delegates the next ten steps to a trained visual manipulation policy. Reply with")
        body = dict(model=self.alias, request_id=name, max_tokens=4, seed=seed,
                    temperature=0 if self.evaluation else 1., top_p=1., return_token_ids=True,
                    return_tokens_as_token_ids=True, logprobs=True, top_logprobs=0,
                    chat_template_kwargs={"enable_thinking": False}, messages=[dict(role="user",content=[
                        dict(type="text", text=text),
                        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + obs["image"]))])])
        request = Request(self.url, json.dumps(body).encode(), {"Content-Type":"application/json"})
        with urlopen(request, timeout=120) as reply:
            result = json.load(reply)
        trace = self.traces / (name + ".pt")
        if result["model"] != self.alias or not trace.exists():
            raise ValueError("Missing or misrouted model trace")
        return (result["choices"][0]["message"]["content"] or "").strip(" \n.\u0060"), str(trace)

    async def __call__(self, *args):
        return await asyncio.to_thread(self.infer, *args)


class DecisionGroups:
    """Sync controller lifecycle, coroutine collection, replayable online resource decisions."""
    incremental_pairs = True

    def __init__(self, args, settings, traces):
        self.args, self.traces = args, traces
        self.options = args.backend_options or {}
        adaptive = self.options.get("adaptive", True)
        self.priority = self.options.get("priority", adaptive)
        self.incremental = self.options.get("incremental", adaptive)
        self.fork = self.options.get("fork", True)
        self.args.physics = self.options.get("physics", "cpu")
        self.args.pose = bool(self.options.get("pi05"))
        if args.group_size != 4 or args.turn_limit != 2:
            raise ValueError("Use --group-size 4 (upper bound) --turn-limit 2")
        self.loop = None
        self.pool = None
        self.arena = None
        self.nonce = time.time_ns()

    def _start(self):
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
            self.thread.start()

    async def setup(self):
        if self.arena is None:
            root = self.args.output / "decision-runs" / str(self.nonce)
            self.arena = await Arena(root, self.args).__aenter__()
            if self.args.pose:
                await self.arena.connect_pi05(**self.options["pi05"])
            bank = await self.arena.build([17,18])
            if "certification" in self.options:
                cert = json.loads(Path(self.options["certification"]).read_text())
                if cert["physics"] != self.args.physics or cert.get("observation", "rgb") != "rgb":
                    raise ValueError("Certification used a different physics or observation backend")
                blocked = enforce(self.arena.store, bank, cert["states"])
                store_json(root / "fallback.json", blocked)
            # Expanding the task-conditional target is explicit and fixed for
            # the entire experiment, including resumed versions of this run.
            if "branch_bank" in self.options:
                from .branches import attach
                attach(self.arena, Path(self.options["branch_bank"]), self.options["bank_sha256"])
            self.allocator = Allocator({k:k.split("/")[0] for k in bank},
                                       coverage=self.options.get("coverage",0.))
            for path in sorted(self.args.output.glob("groups/*/allocation.json")):
                self.feedback(json.loads(path.read_text()))
            store_json(root / "train-bank.json", dict(bank))
            self.start = time.monotonic()

    def feedback(self, record):
        for pair in record["feedback"]:
            self.allocator.observe(record["plan"]["state"], **pair)

    async def collect(self, gid, binding, output):
        await self.setup()
        seed = 520481 + 100*gid
        plan = self.allocator.propose(seed, self.priority)
        state = plan["state"]
        policy = VisionPolicy(self.args, self.traces, binding)
        feedback, rows = [], []
        p = 1.
        for j in (0,1):
            start = time.monotonic()
            pair = await asyncio.gather(*(self.arena.branch(state, f"rua-{self.nonce}-{gid}-{i}",
                                         seed+10*i, policy, fork=self.fork,
                                         capture=self.options.get("capture",False)) for i in range(2*j, 2*j+2)))
            await self.arena.graph.drain()
            for row in pair:
                # Terminal success dominates. Use a quantized simulator return to distinguish
                # partial progress, with no extra credit for replaying a shared prefix.
                row.update(pair=j, proposal=plan["proposal"], target=plan["target"], inclusion=p,
                           policy_version=binding["weight_sha256"][:16])
                row["reward"] += .01 * round(row["dense"], 1)
            rewards = [r["reward"] for r in pair]
            feedback.append(dict(rewards=rewards, successes=[r["task_success"] for r in pair],
                                 seconds=time.monotonic()-start))
            rows.extend(pair)
            if j == 0:
                p = extension_probability(plan, rewards, self.incremental)
                if random.Random(seed+87).random() >= p:
                    break
        record = dict(plan=plan, feedback=feedback, extension=p, size=len(rows))
        self.feedback(record)
        store_json(output / "allocation.json", record)
        store_json(self.arena.root / "online.json", self.allocator.report())
        print("Decision", gid, binding["revision"], state, len(rows), [r["reward"] for r in rows], flush=True)
        return rows

    async def __call__(self, group_id, binding, output, slots, pool):
        self._start()
        future = asyncio.run_coroutine_threadsafe(self.serial(group_id, binding, output), self.loop)
        return await asyncio.wrap_future(future)

    async def serial(self, *args):
        if self.pool is None:
            self.pool = asyncio.Lock()
        async with self.pool:
            return await self.collect(*args)

    async def evaluate(self, initial, updates):
        await self.setup()
        arena = self.arena
        store_json(arena.root / "profile.json", profile(arena.graph.events, time.monotonic()-self.start, arena.capacity))
        await arena.build([101, 102])
        # A capture-enabled run also indexes descendants of training episodes.
        # Evaluation must use only the explicit, independent seed bank.
        held = held_states(arena.indices)
        begin = min(u["rollout_admitted_ns"] for u in updates)
        earliest = min(json.loads(p.read_text())["admitted_ns"] for p in self.args.output.glob("groups/*/admission.json"))
        gpus = {self.args.policy_gpu, *self.args.render_gpus, int(os.environ["CUDA_VISIBLE_DEVICES"])}
        if self.args.pose:
            gpus.add(self.options["pi05"]["gpu"])
        devices = len(gpus)
        results = []
        for step in sorted({0, len(updates)//2, len(updates)}):
            entry = updates[step-1]["publication"] if step else None
            binding = entry["active"] if entry else initial
            seconds = (entry["routing_committed_ns"] - min(begin, earliest))/1e9 if step else 0.
            policy = VisionPolicy(self.args, self.traces, binding, evaluation=True)
            rows = await asyncio.gather(*(arena.branch(s, f"eval-{self.nonce}-{step}-{i}", 80+i, policy)
                                          for i,s in enumerate(held)))
            await arena.graph.drain()
            hits = sum(r["task_success"] for r in rows)
            results.append(dict(step=step, revision=binding["revision"], seconds=seconds,
                                gpu_hours=seconds*devices/3600, hits=hits, n=len(rows), accuracy=hits/len(rows)))
            store_json(arena.root / f"held-{step}.json", rows)
            print("Evaluation", results[-1], flush=True)
        store_json(self.args.output / "accuracy.json", dict(points=results, target=.75,
                   first_reached=next((p for p in results if p["accuracy"] >= .75), None)))

    def evaluate_versions(self, initial, updates):
        self._start()
        asyncio.run_coroutine_threadsafe(self.evaluate(initial, updates), self.loop).result()

    def close(self):
        if self.loop is None:
            return
        try:
            if self.arena is not None:
                asyncio.run_coroutine_threadsafe(self.arena.stack.aclose(), self.loop).result(timeout=45)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()


def held_states(indices):
    labels = sorted(k for k in indices if k.split("/")[1] in ("101", "102") and
                    k.split("/")[2] in ("hover", "contact_ready"))
    if len(labels) != 8:
        raise ValueError("Missing held-out decision states")
    return labels
