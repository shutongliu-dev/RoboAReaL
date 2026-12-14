"""Run an isolated simulator process locally or through an existing SSH host."""

import asyncio
import json
import shlex
from pathlib import Path


def worker_command(python, root, module, *, gpu, host=None, arguments=()):
    argv = ["env", "-u", "PYTHONPATH", f"PYTHONPATH={root}", f"CUDA_VISIBLE_DEVICES={gpu}",
            str(python), "-u", "-m", module, *map(str, arguments)]
    if host is None:
        return argv
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", host, shlex.join(argv)]


class SimulatorWorker:
    """Single-episode JSON-lines channel. Large observations travel over stdout."""

    def __init__(self, command, log: Path, timeout):
        self.command = command
        self.log = log
        self.timeout = timeout

    async def __aenter__(self):
        with self.log.open("wb") as stderr:
            self.process = await asyncio.create_subprocess_exec(
                *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=stderr, limit=2**21,
            )
        return self

    async def exchange(self, action):
        async with asyncio.timeout(self.timeout):
            self.process.stdin.write((json.dumps(action) + "\n").encode())
            await self.process.stdin.drain()
            line = await self.process.stdout.readline()
        if not line:
            raise OSError(f"Simulator worker returned EOF. See {self.log}")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"Simulator rejected a request: {response['error']}")
        return response

    async def __aexit__(self, *exc):
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 3)
        except TimeoutError:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            await self.process.wait()
