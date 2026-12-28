"""Upstream SingleTaskSession adapter for the version-pinned Qwen backend."""

import asyncio
import json
from pathlib import Path

from uni_robot_agent.agents.registry import register_agent
from uni_robot_agent.context.prompt import Prompt
from uni_robot_agent.execution.code_as_policy import Robot
from uni_robot_agent.session import SingleTaskSession
from uni_robot_agent.telemetry.tracer import NullTracer


@register_agent("roboareal_qwen")
class SessionAgent:
    """One synchronous SDK session owns one asynchronous physical branch."""

    def __init__(self, *, model, drive, loop):
        self.drive = drive
        self.loop = loop
        self.future = None
        self.model = model

    def run(self, *, code_policy, session_dir, prompt, max_turns, **kwargs):
        with Robot(
            code_policy.env["UNI_ROBOT_AGENT_CODE_URL"],
            image_dir=code_policy.env["UNI_ROBOT_AGENT_CODE_IMAGES"],
        ) as robot:
            (session_dir / "schemas.json").write_text(json.dumps(robot.schemas))
            (session_dir / "prompt.txt").write_text(prompt.flatten())

            def invoke(name):
                receipt = robot.call(name)
                if receipt.call_ok is False or receipt.error:
                    raise RuntimeError(f"Tool failed: {receipt.error}")
                return receipt.call_id

            self.future = asyncio.run_coroutine_threadsafe(self.drive(invoke), self.loop)
            return self.future.result()

    def finalize_without_provider(self, result, session_dir):
        (session_dir / "result.json").write_text(
            json.dumps(
                dict(
                    model=self.model,
                    success=result.success,
                    turns=result.turns_used,
                    calls=result.tool_calls,
                    reason=result.stop_reason,
                )
            )
        )

    def cancel(self, reason):
        if self.future and not self.future.done():
            self.future.cancel()

    def close(self):
        self.cancel("closed")


async def run_session(path, task, model, toolkit, executor, bus, drive, budget):
    path = Path(path)
    path.mkdir(parents=True)
    session = SingleTaskSession(
        agent_backend="roboareal_qwen",
        model=model,
        agent_options=dict(interaction_mode="code_as_policy", drive=drive, loop=asyncio.get_running_loop()),
        toolkit=toolkit,
        executor=executor,
        prompt_builder=lambda name: Prompt(user=name),
        bus=bus,
        session_dir=path,
        artifacts=None,
        tracer=NullTracer(),
        max_turns=budget,
    )
    try:
        result = await asyncio.to_thread(session.run, task)
        if result.error or result.train_error:
            raise RuntimeError(result.error or result.train_error)
        return result
    finally:
        session.close()
