"""ManiSkill tools for the Uni-Robot-Agent runtime and an on-policy VLM driver."""

import ast
import asyncio
import hashlib
import time

from .learning import VisionPolicy
from .runtime import plan_motion, restored_view_key


def parse_program(source, allowed):
    """Parse one or two zero-argument calls from the allowed set."""
    if not isinstance(source, str):
        return []
    source = source.removeprefix("python\n")
    try:
        body = ast.parse(source.strip()).body
    except (SyntaxError, ValueError):
        return []
    if not 1 <= len(body) <= 2:
        return []
    calls = []
    for node in body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            return []
        call = node.value
        if call.args or call.keywords or not isinstance(call.func, ast.Name) or call.func.id not in allowed:
            return []
        calls.append(call.func.id)
    return calls


class ProgramPolicy(VisionPolicy):
    def __init__(self, args, *rest, **kwargs):
        super().__init__(args, *rest, **kwargs)
        self.limit = args.turn_limit
        self.milestones = args.backend_options.get("milestones", False)
        self.contact = args.backend_options.get("contact", False)
        if self.contact and self.hybrid:
            raise ValueError("The three-command contact ablation excludes actor delegation")
        self.session = args.backend_options.get("session", False)
        self.precision = args.backend_options.get("precision", False)

    async def run_episode(
        self, arena, state, identity, seed, capture, i, w, submit, previous, tools, context, ack, start, fork
    ):
        from uni_robot_agent.agents.contracts import AgentResult
        from uni_robot_agent.context.prompt import Prompt
        from uni_robot_agent.events import EventBus
        from uni_robot_agent.execution.code_as_policy.bridge import CodePolicyBridge
        from uni_robot_agent.execution.serial import SerialToolExecutor
        from uni_robot_agent.tools.toolkit import ToolDef, Toolkit, ToolOutput

        toolkit = Toolkit()
        bus = EventBus()
        toolkit.set_event_bus(bus)
        loop = asyncio.get_running_loop()
        task, reset_seed, stage = state.split("/")
        key = parent = arena.indices[state]
        view_key = restored_view_key(key, ack)
        elapsed = arena.store.load(key)["physical"]["elapsed"]
        outcome = dict(success=False, terminal=False, elapsed=elapsed, last_reward=0.0, reward=0.0)
        best = 0.0
        traces, images, programs, decisions, receipts = [], [], [], [], []
        directions = dict(lower=(0.0, -1.0), push=(1.0, 0.0), pull=(-1.0, 0.0))
        descriptions = dict(
            lower="lower fingers to table", push="sweep 6 cm forward (+X)", pull="sweep 6 cm backward (-X)"
        )
        if self.precision:
            descriptions.update(
                push="move +X by 4 cm at unchanged height",
                pull="move -X by 4 cm at unchanged height",
                lower="set Z to 0.03 m at unchanged XY",
            )
        if arena.vla:
            descriptions["actor"] = "delegate ten steps to the visual manipulation policy"
        seq = 0

        async def node(kind, operation, hardware=False):
            nonlocal previous, seq

            async def run(_):
                return await operation()

            seq += 1
            previous = submit(f"{seq}/{kind}", kind, run, [previous], hardware)
            return await arena.graph.tasks[previous]

        async def execute(name):
            nonlocal outcome, best
            if name == "actor":
                observation = await node(
                    "render",
                    lambda: arena.observe(w, view_key, fork and not receipts, view="native"),
                    True,
                )
                cmd = await node(
                    "vla",
                    lambda: arena.vla.exchange(
                        dict(op="infer", seed=seed + len(receipts), observation=observation)
                    ),
                )
            else:
                cmd = await node("motion", lambda: plan_motion(directions[name], tools["tcp"]))
                if name != "lower":
                    cmd.update(steps=4 if self.precision else 5)
                    cmd["target"][0] = (
                        tools["tcp"][0] + (0.04 if self.precision else 0.06) * directions[name][0]
                    )
            outcome = await node("physics", lambda: w.exchange(cmd), True)
            best = max(best, outcome["last_reward"])
            tools.setdefault("origin", stage)
            tools.setdefault("commands", []).append(cmd)
            tools.update(tcp=outcome["tcp"], last_command=name)
            receipt = dict(
                tool=name, ok=True, elapsed=outcome["elapsed"], tcp=[round(x, 4) for x in tools["tcp"]]
            )
            receipts.append(receipt)
            context.append(receipt)
            return ToolOutput(extra=dict(receipt=receipt, terminated=outcome["terminal"]))

        def bind(name):
            def handler():
                return asyncio.run_coroutine_threadsafe(execute(name), loop).result(timeout=240)

            return ToolDef(
                name,
                dict(
                    name=name, description=descriptions[name], input_schema=dict(type="object", properties={})
                ),
                handler,
                provider_id="maniskill",
            )

        toolkit.register_tools([bind(name) for name in descriptions])
        toolkit.set_solved_fn(lambda: outcome["success"])
        executor = SerialToolExecutor(toolkit)
        available = ", ".join(f"{k}() {v}" for k, v in descriptions.items())
        geometry = (
            "Table contact requires TCP Z near 0.03 m. At high Z horizontal motion misses "
            "the cube. Forward is +X. The cube must slide about 20 cm. "
            if self.precision
            else ""
        )
        invalid = 0
        budget = self.limit - tools.get("program_turns", 0)
        call_ids = []

        async def drive(invoke):
            nonlocal invalid, parent
            if budget < 1:
                raise ValueError("Exhausted decision budget")
            obs = None
            for turn in range(budget):
                # An invalid program consumes a turn without changing the scene.
                if obs is None:
                    obs = await node("render", lambda: arena.observe(w, view_key, fork and turn == 0), True)
                images.append(hashlib.sha256(obs["image"].encode()).hexdigest())
                prompt = Prompt(
                    system="Control a Panda. Return Python only. Write one or two calls, no arguments, "
                    "one per line. Available: " + available,
                    user=f"Task {task}: slide the blue cube onto the red and white goal. "
                    f"{geometry}TCP XYZ (m): {[round(x, 3) for x in obs['tcp']]}. "
                    f"Recent receipts: {context[-3:]}. Next code:",
                ).flatten()
                if self.contact:
                    prompt = (
                        "Python controls a Panda. Each turn choose one exact command. "
                        "lower() descends to table level. push() slides forward at current height. "
                        "pull() slides backward at current height. A horizontal move above the table will miss. "
                        f"Task: {task}. Gripper height: {round(obs['tcp'][2] * 100)} cm. Table level: 3 cm. "
                        "Choose one line of Python. Allowed commands:\nlower()\npush()\npull()\n"
                        "Output only your next line."
                    )
                source, trace = await node(
                    "vlm",
                    lambda: asyncio.to_thread(
                        self.generate, f"ag-{identity}-t{turn}", seed + turn, prompt, obs, 16
                    ),
                )
                tools["program_turns"] = tools.get("program_turns", 0) + 1
                traces.append(trace)
                programs.append(source)
                calls = await node("cap", lambda: asyncio.to_thread(parse_program, source, descriptions))
                if not calls or (self.contact and len(calls) != 1):
                    invalid += 1
                    context.append(dict(tool="invalid_program", ok=False))
                    continue
                obs = None
                for name in calls:
                    call_ids.append(await asyncio.to_thread(invoke, name))
                    if outcome["terminal"]:
                        break
                if outcome["terminal"]:
                    break
                if capture and turn + 1 < budget:
                    snapshot = await node("transfer", lambda: w.exchange({"op": "snapshot"}), True)
                    parent = arena.store.save(
                        **snapshot,
                        node=f"{identity}-{turn}",
                        context=context,
                        tools=tools,
                        rng={"policy_seed": seed + turn + 1},
                        parent=parent,
                    )
                    label = f"{task}/{reset_seed}/{parent}"
                    arena.indices[label] = parent
                    decisions.append(label)
            return AgentResult(
                success=outcome["success"],
                turns_used=len(traces),
                tool_calls=len(receipts),
                stop_reason="environment" if outcome["terminal"] else "turn_limit",
                elapsed_s=time.monotonic() - start,
            )

        try:
            if self.session:
                from .session import run_session

                result = await run_session(
                    arena.root / "sessions" / identity,
                    task,
                    self.alias,
                    toolkit,
                    executor,
                    bus,
                    drive,
                    budget,
                )
            else:
                bridge = CodePolicyBridge(executor, event_bus=bus)

                def invoke(name):
                    response = bridge.call(name, {})
                    if not response.output or not response.output.success:
                        raise RuntimeError(f"Uni-Robot-Agent tool {name} failed: {response.output}")
                    return bridge.tool_execution_seq

                try:
                    result = await drive(invoke)
                finally:
                    bridge.close()
        finally:
            executor.close()
            toolkit.close()
        reward = float(result.success) + 0.05 * round(outcome["last_reward"], 2) - 0.02 * invalid
        if self.milestones:
            # Suppress tiny last-frame fluctuations. Reward first passage into
            # substantive simulator progress bins, with success dominant.
            reward = float(result.success) + 0.05 * sum(best >= x for x in (0.25, 0.4, 0.6, 0.8))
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
            actions=programs,
            task_success=result.success,
            decisions=decisions,
            fork=fork,
            receipts=receipts,
            call_ids=call_ids,
            stop_reason=result.stop_reason,
            invalid=invalid,
            reward=reward,
            dense=outcome["reward"],
            elapsed=outcome["elapsed"],
            image_digests=images,
            seconds=time.monotonic() - start,
        )
