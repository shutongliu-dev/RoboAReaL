"""Run an isolated simulator process locally or through an existing SSH host."""

import asyncio
import json
import shlex
from pathlib import Path

from .wire import frame, length, unpack


def worker_command(python, root, module, *, gpu, host=None, arguments=()):
    argv = ["env", "-u", "PYTHONPATH", f"PYTHONPATH={root}", f"CUDA_VISIBLE_DEVICES={gpu}",
            str(python), "-u", "-m", module, *map(str, arguments)]
    if host is None:
        return argv
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "--", host, shlex.join(argv)]


class SimulatorWorker:
    """Single-episode JSON-lines or framed MessagePack channel."""

    def __init__(self, command, log: Path, timeout, *, binary=False):
        self.binary = binary
        self.sent = self.received = 0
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
            data = frame(action) if self.binary else (json.dumps(action) + "\n").encode()
            self.sent += len(data)
            self.process.stdin.write(data)
            await self.process.stdin.drain()
            if self.binary:
                header = await self.process.stdout.readexactly(4)
                line = await self.process.stdout.readexactly(length(header))
            else:
                line = await self.process.stdout.readline()
            self.received += len(line)+(4 if self.binary else 0)
        if not line:
            raise OSError(f"Simulator worker returned EOF. See {self.log}")
        response = unpack(line) if self.binary else json.loads(line)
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
