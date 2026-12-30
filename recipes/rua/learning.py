"""Native AReaL backend with a persistent, loop-owned GPU worker fleet."""

import asyncio
import json
import os
from pathlib import Path
import random
import threading
import time
from urllib.request import Request, urlopen

from roboareal.sampling import strategy
from roboareal.backends.publication import store_json
from roboareal.execution import profile
from roboareal.conformance import enforce
from .runtime import Arena, TASKS


class VisionPolicy:
    resource = "vlm"

    def __init__(self, args, traces, binding, *, evaluation=False):
        from roboareal.inference.router import ReplicaPool

        self.router = getattr(args, "router", None) or ReplicaPool([args.port])
        self.digest = binding.get("weight_sha256")
        self.kind = binding.get("kind", "lora")
        self.alias, self.traces, self.evaluation = binding["alias"], traces, evaluation
        self.hybrid = getattr(args, "pose", False)

    def infer(self, identity, seed, turn, obs, context):
        name = f"ag-{identity}-t{turn}"
        text = (
            "Control a Panda in this simulation. Move the blue cube onto the red and white circular goal. "
            "World +X is forward. Choose a tool: A sweeps forward (+X), B sweeps backward (-X), "
            "C lowers the fingers to table height. Reply with exactly one letter A, B or C. "
            f"Last tool: {context[-1]['tool']}. Height in meters: {obs['tcp'][2]:.3f}."
        )
        if self.hybrid:
            text = text.replace("A, B or C", "A, B, C or D").replace(
                "Reply with",
                "D delegates the next ten steps to a trained visual manipulation policy. Reply with",
            )
        return self.generate(name, seed, text, obs, 4)

    def generate(self, name, seed, text, obs, limit):
        body = dict(
            model=self.alias,
            request_id=name,
            max_tokens=limit,
            seed=seed,
            temperature=0 if self.evaluation else 1.0,
            top_p=1.0,
            return_token_ids=True,
            return_tokens_as_token_ids=True,
            logprobs=True,
            top_logprobs=0,
            chat_template_kwargs={"enable_thinking": False},
            messages=[
                dict(
                    role="user",
                    content=[
                        dict(type="text", text=text),
                        dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + obs["image"])),
                    ],
                )
            ],
        )
        with self.router.lease(self.alias, self.digest, visual_key=hash(obs["image"])) as port:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urlopen(request, timeout=120) as reply:
                result = json.load(reply)
        trace = self.traces / (name + ".pt")
        if (self.kind == "lora" and result["model"] != self.alias) or not trace.exists():
            raise ValueError("Missing or misrouted model trace")
        return (result["choices"][0]["message"]["content"] or "").strip(" \n.\u0060"), str(trace)

    async def __call__(self, *args):
        return await asyncio.to_thread(self.infer, *args)


def draw_seed(group, turn_limit):
    return 520481 + 10 * max(10, turn_limit) * group


def planned_scenes(sampler, gids, turn_limit):
    preview = getattr(sampler, "preview", None)
    if not callable(preview):
        raise ValueError("Ordered lookahead requires a pure, deterministic preview")
    for gid in gids:
        task, seed, _ = preview(draw_seed(gid, turn_limit)).split("/")
        yield task, int(seed)


class DecisionGroups:
    """Sync controller lifecycle, coroutine collection, replayable online resource decisions."""

    incremental_pairs = True

    def __init__(self, args, settings, traces):
        self.args, self.traces = args, traces
        self.options = args.backend_options or {}
        adaptive = self.options.get("adaptive", True)
        self.priority = self.options.get("priority", adaptive)
        self.fork = self.options.get("fork", True)
        self.args.physics = self.options.get("physics", "cpu")
        self.args.verified_replay = self.options.get("verified_replay", False)
        if self.args.verified_replay and self.args.physics != "cpu":
            raise ValueError("Verified control replay requires CPU physics")
        self.args.dedup = self.options.get("dedup", False)
        self.args.visual_cache = int(self.options.get("visual_cache_bytes", 16 << 20))
        self.args.sim_retries = int(self.options.get("sim_retries", 0))
        self.args.binary = self.options.get("binary", False)
        self.args.nodes = self.options.get("nodes")
        self.args.pose = bool(self.options.get("pi05"))
        local = not any(node.get("host") for node in self.args.nodes or []) and not getattr(
            args, "worker_host", None
        )
        self.args.shared_rgb = self.options.get(
            "shared_rgb", self.args.pose and local and Path("/dev/shm").is_dir()
        )
        self.tree = self.options.get("tree")
        if self.tree:
            if self.options.get("branch_bank") or not self.fork:
                raise ValueError("Online tree requires direct forks from the training bank")
            args.state_root = args.output / "tree-states"
        self.concurrency = int(self.options.get("concurrent_groups", 1))
        self.held = self.options.get("held_seeds", [101, 102])
        if (
            not self.held
            or len(set(self.held)) != len(self.held)
            or set(self.held).intersection(self.options.get("train_seeds", [17, 18]))
        ):
            raise ValueError("Require unique evaluation seeds disjoint from training")
        self.programs = self.options.get("harness") == "uni_robot_agent"
        if self.concurrency < 1:
            raise ValueError("Need a positive number of concurrent groups")
        if args.group_size != 4 or (not self.programs and args.turn_limit != 2):
            raise ValueError("Use --group-size 4 (upper bound) --turn-limit 2")
        self.guard = threading.Lock()
        self.loop = None
        self.pool = None
        self.arena = None
        self.stream = None
        self.nonce = time.time_ns()

    def _start(self):
        with self.guard:
            self._ensure_thread()

    def _ensure_thread(self):
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
            self.thread.start()

    async def setup(self):
        if self.pool is None:
            self.pool = asyncio.Semaphore(self.concurrency)
            self.initializing = asyncio.create_task(self._setup())
        await asyncio.shield(self.initializing)

    async def _setup(self):
        if self.arena is None:
            root = self.args.output / "decision-runs" / str(self.nonce)
            self.arena = await Arena(root, self.args).__aenter__()
            if self.args.pose:
                await self.arena.connect_pi05(**self.options["pi05"])
            seeds = self.options.get("train_seeds", [17, 18])
            depth = self.options.get("lookahead", 0)
            if depth:
                if self.tree or any(k in self.options for k in ("certification", "branch_bank")):
                    raise ValueError("Manifest validation requires a materialized training bank")
                bank = {
                    f"{task}/{seed}/{stage}": None
                    for task in TASKS
                    for seed in seeds
                    for stage in ("hover", "contact_ready")
                }
            else:
                bank = await self.arena.build(seeds)
            if any(int(k.split("/")[1]) in self.held for k in bank):
                raise ValueError("Evaluation seed included in training")
            bank = dict(bank)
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
                bank = dict(self.arena.indices)
            self.allocator = strategy({k: k.split("/")[0] for k in bank}, self.options)
            records = [
                json.loads(p.read_text())
                for p in sorted(self.args.output.glob("groups/*/allocation.json"))
                if (p.parent / "rollouts.json").exists()
            ]
            for record in sorted(records, key=lambda r: r.get("event_ns", 0)):
                self.feedback(record)
            if depth:
                order = None
                if self.options.get("ordered_lookahead"):
                    # Completed groups are replayed from the journal. Unknown future groups
                    # only trigger fixture setup, never policy calls or reward updates.
                    todo = (
                        i
                        for i in range(self.args.max_groups)
                        if not (self.args.output / "groups" / f"{i:04d}" / "rollouts.json").exists()
                    )
                    if not callable(getattr(self.allocator, "preview", None)):
                        raise ValueError("Ordered lookahead requires a deterministic preview")
                    order = planned_scenes(self.allocator, todo, self.args.turn_limit)
                self.stream = self.arena.stream(seeds, depth, order=order)
            store_json(root / "train-bank.json", dict(bank))
            self.start = time.monotonic()

    def feedback(self, record):
        for pair in record["feedback"]:
            self.allocator.observe(record["plan"]["state"], **pair)

        event = record.get("expansion")
        if event:
            label, parent = event["label"], event["parent"]
            task, seed, key = label.split("/")
            if [task, seed] != parent.split("/")[:2] or parent != record["plan"]["state"]:
                raise ValueError("Fork crossed a training lineage")
            cursor = key
            while cursor and cursor != self.arena.indices[parent]:
                cursor = self.arena.store.load(cursor)["parent"]
            if not cursor or cursor == key:
                raise ValueError("Snapshot does not descend from the sampled state")
            self.arena.indices[label] = key
            self.allocator.expand(event)

    def policy(self, binding, evaluation=False):
        cls = VisionPolicy
        if self.programs:
            from .harness import ProgramPolicy

            cls = ProgramPolicy
        return cls(self.args, self.traces, binding, evaluation=evaluation)

    async def collect(self, gid, binding, output):
        await self.setup()
        stride = max(10, self.args.turn_limit)
        seed = draw_seed(gid, self.args.turn_limit)
        plan = self.allocator.propose(seed, self.priority)
        state = plan["state"]
        if self.stream:
            task, s, _ = state.split("/")
            await self.stream.need((task, int(s)), group=gid)
        policy = self.policy(binding)
        feedback, rows = [], []
        p = 1.0
        for j in (0, 1):
            start = time.monotonic()
            pair = await asyncio.gather(
                *(
                    self.arena.branch(
                        state,
                        f"rua-{self.nonce}-{gid}-{i}",
                        seed + stride * i,
                        policy,
                        fork=self.fork,
                        capture=(
                            self.allocator.depth[state] < self.allocator.limit
                            if self.tree
                            else self.options.get("capture", False)
                        ),
                    )
                    for i in range(2 * j, 2 * j + 2)
                )
            )
            await self.arena.graph.drain(f"rua-{self.nonce}-{gid}-")
            for row in pair:
                # Terminal success dominates. Use a quantized simulator return to distinguish
                # partial progress, with no extra credit for replaying a shared prefix.
                row.update(
                    pair=j,
                    proposal=plan["proposal"],
                    target=plan["target"],
                    inclusion=p,
                    policy_version=binding["weight_sha256"][:16],
                )
                if not self.programs:
                    row["reward"] += 0.01 * round(row["dense"], 1)
            rewards = [r["reward"] for r in pair]
            feedback.append(
                dict(
                    rewards=rewards,
                    successes=[r["task_success"] for r in pair],
                    seconds=time.monotonic() - start,
                )
            )
            rows.extend(pair)
            if j == 0:
                p = self.allocator.extension(plan, rewards, [r["task_success"] for r in pair])
                if not 0 < p <= 1:
                    raise ValueError("Invalid extension propensity")
                if random.Random(seed + 87).random() >= p:
                    break
        record = dict(plan=plan, feedback=feedback, extension=p, size=len(rows), event_ns=time.time_ns())
        if self.tree:
            record["expansion"] = self.allocator.discover(state, rows)
            record["depth"] = self.allocator.depth[state]
            for row in rows:
                for label in row["decisions"]:
                    self.arena.indices.pop(label, None)
        self.feedback(record)
        store_json(output / "allocation.json", record)
        store_json(self.arena.root / "online.json", self.allocator.report())
        print("Decision", gid, binding["revision"], state, len(rows), [r["reward"] for r in rows], flush=True)
        return rows

    async def __call__(self, group_id, binding, output, slots, pool):
        self._start()
        future = asyncio.run_coroutine_threadsafe(self.admit(group_id, binding, output), self.loop)
        return await asyncio.wrap_future(future)

    async def admit(self, *args):
        await self.setup()
        async with self.pool:
            return await self.collect(*args)

    async def evaluate(self, initial, updates):
        await self.setup()
        arena = self.arena
        store_json(
            arena.root / "profile.json",
            profile(arena.graph.events, time.monotonic() - self.start, arena.capacity),
        )
        store_json(
            arena.root / "cache.json",
            dict(
                **arena.store.cache_stats(),
                visual=arena.visual.stats(),
                workers=[getattr(w, "events", []) for w in arena.fleet.workers],
            ),
        )
        if self.stream:
            await self.stream.close()
            store_json(arena.root / "preparation.json", self.stream.records)
            store_json(arena.root / "waits.json", self.stream.waits)
            store_json(arena.root / "train-bank.json", dict(arena.indices))
        await arena.build(self.held)
        # A capture-enabled run also indexes descendants of training episodes.
        # Evaluation must use only the explicit, independent seed bank.
        held = held_states(arena.indices, self.held)
        begin = min(u["rollout_admitted_ns"] for u in updates)
        earliest = min(
            json.loads(p.read_text())["admitted_ns"] for p in self.args.output.glob("groups/*/admission.json")
        )
        gpus = {
            self.args.policy_gpu,
            *getattr(self.args, "replica_gpus", []),
            *map(int, os.environ["CUDA_VISIBLE_DEVICES"].split(",")),
        }
        for node in arena.nodes:
            gpus.add((node["host"], node["gpu"]) if node.get("host") else node["gpu"])
        if self.args.pose:
            gpus.add(self.options["pi05"]["gpu"])
        devices = len(gpus)
        results = []
        interval = self.options.get("eval_every", max(1, len(updates) // 2))
        steps = sorted({*range(0, len(updates), interval), len(updates)})
        if initial.get("kind") == "full":
            # A single in-place engine can only evaluate the current policy.
            steps = [len(updates)]
        for step in steps:
            entry = updates[step - 1]["publication"] if step else None
            binding = entry["active"] if entry else initial
            seconds = (entry["routing_committed_ns"] - min(begin, earliest)) / 1e9 if step else 0.0
            policy = self.policy(binding, evaluation=True)
            rows = await asyncio.gather(
                *(
                    arena.branch(s, f"eval-{self.nonce}-{step}-{i}", 80 + i, policy)
                    for i, s in enumerate(held)
                )
            )
            await arena.graph.drain()
            hits = sum(r["task_success"] for r in rows)
            by_stage = {
                stage: sum(row["task_success"] for row in rows if row["case"].endswith("/" + stage))
                for stage in ("hover", "contact_ready")
            }
            results.append(
                dict(
                    by_stage=by_stage,
                    step=step,
                    revision=binding["revision"],
                    seconds=seconds,
                    gpu_hours=seconds * devices / 3600,
                    hits=hits,
                    n=len(rows),
                    accuracy=hits / len(rows),
                )
            )
            store_json(arena.root / f"held-{step}.json", rows)
            print("Evaluation", results[-1], flush=True)
        if self.options.get("router_study"):
            from .recheck import compare

            if self.programs:
                raise ValueError("The paired recheck benchmark requires VisionPolicy")
            await compare(arena, policy, held, arena.root / "recheck.json", **self.options["router_study"])
        if self.options.get("scale_probe"):
            from .scaling import sweep

            await sweep(arena, policy, list(dict.fromkeys(held[:4] + held[-4:])), f"sweep-{self.nonce}")
        store_json(
            self.args.output / "accuracy.json",
            dict(
                points=results,
                target=0.75,
                first_reached=next((p for p in results if p["accuracy"] >= 0.75), None),
            ),
        )

    def evaluate_versions(self, initial, updates):
        self._start()
        asyncio.run_coroutine_threadsafe(self.evaluate(initial, updates), self.loop).result()

    async def _close_arena(self):
        try:
            if self.stream:
                await self.stream.close()
                store_json(self.arena.root / "preparation.json", self.stream.records)
                store_json(self.arena.root / "waits.json", self.stream.waits)
        finally:
            await self.arena.stack.aclose()

    def close(self):
        if self.loop is None:
            return
        try:
            if self.arena is not None:
                asyncio.run_coroutine_threadsafe(self._close_arena(), self.loop).result(timeout=45)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()


def held_states(indices, seeds=(101, 102)):
    labels = sorted(
        k for k in indices if int(k.split("/")[1]) in seeds and k.split("/")[2] in ("hover", "contact_ready")
    )
    if len(labels) != 4 * len(seeds):
        raise ValueError("Missing held-out decision states")
    return labels
