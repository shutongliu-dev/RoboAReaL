"""Minimal visual policy recipe for the ManiSkill PushCube environment."""

import asyncio
import json
import socket
import time
from pathlib import Path
from urllib.request import Request, urlopen

from roboareal.backends.journal import read_json
from roboareal.backends.publication import store_json
from roboareal.backends.worker import SimulatorWorker, worker_command

from .worker import ACTIONS


def simulator_command(args, gpu, seed):
    root = args.worker_root or Path(__file__).resolve().parents[2]
    return worker_command(
        args.maniskill_python,
        root,
        "recipes.maniskill.worker",
        gpu=gpu,
        host=args.worker_host,
        arguments=("--seed", seed),
    )


class ManiSkillGroups:
    def __init__(self, args, traces):
        self.args = args
        self.traces = traces

    def infer(self, binding, name, observation, seed, prior):
        description = (
            "Move the Panda in simulation so the blue cube reaches the red-white target. "
            "Forward is +world-X; left is +world-Y. Choose one motion: "
            + ", ".join(ACTIONS)
            + ". Output only its name. Last motion: "
            + prior
        )
        body = {
            "model": binding["alias"],
            "request_id": name,
            "seed": seed,
            "temperature": 0.9,
            "max_tokens": 32,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "logprobs": True,
            "top_logprobs": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": description},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + observation["image"]},
                        },
                    ],
                }
            ],
        }
        request = Request(
            f"http://127.0.0.1:{self.args.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=150) as response:
            result = json.load(response)
        if binding.get("kind", "lora") == "lora" and result["model"] != binding["alias"]:
            raise ValueError("ManiSkill received a response from a different pinned policy")
        choices = result["choices"]
        action = (choices[0]["message"]["content"] or "").strip().lower().strip("` .\n")
        trace = self.traces / f"{name}.pt"
        if not trace.is_file():
            raise ValueError(f"Provider did not save {trace.name}")
        return action, str(trace)

    async def episode(self, identity, seed, gpu, binding, output):
        destination = output / f"{identity}.json"
        if destination.exists():
            return read_json(destination)
        nonce = time.time_ns()
        log = output / f"{identity}-{nonce}.log"
        times = dict(simulator_seconds=0.0, policy_seconds=0.0)
        moves, turns = [], []
        penalty, reward = 0.0, 0.0
        begin = time.monotonic()
        async with SimulatorWorker(
            simulator_command(self.args, gpu, 17), log, self.args.episode_timeout
        ) as worker:
            state = await worker.exchange({"action": "observe"})
            times["simulator_seconds"] += time.monotonic() - begin
            prior = "none"
            for index in range(self.args.turn_limit):
                start = time.monotonic()
                action, trace = await asyncio.to_thread(
                    self.infer, binding, f"ag-{identity}-{nonce}-t{index}", state, seed + index, prior
                )
                times["policy_seconds"] += time.monotonic() - start
                turns.append(trace)
                if action not in ACTIONS:
                    penalty += 0.05
                    action = "hold"
                start = time.monotonic()
                state = await worker.exchange({"action": action})
                times["simulator_seconds"] += time.monotonic() - start
                reward = state["reward"]
                moves.append(action)
                prior = action
                if state["terminated"]:
                    break
        record = {
            "identity": identity,
            "case": "PushCube-v1",
            "turns": turns,
            "moves": moves,
            "policy_version": binding["weight_sha256"][:16],
            "task_success": state["success"],
            "reward": reward - penalty,
            "worker_host": state["host"],
            "controller_host": socket.gethostname(),
            "wall_seconds": time.monotonic() - begin,
            **times,
        }
        store_json(destination, record)
        return record

    async def collect(self, group_id, binding, output, slots, pool):
        async def sample(index):
            gpu = slots.get_nowait()
            try:
                identity = group_id * self.args.group_size + index
                return await self.episode(
                    f"maniskill-{identity}", 8172 + identity * 100, gpu, binding, output
                )
            finally:
                slots.put(gpu)

        # Start at most one episode per assigned slot, even when a group is wider than the pool.
        rows = []
        for start in range(0, self.args.group_size, self.args.workers):
            end = min(self.args.group_size, start + self.args.workers)
            rows.extend(await asyncio.gather(*(sample(index) for index in range(start, end))))
        return rows
