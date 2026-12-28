"""Run an isolated simulator process locally or through an existing SSH host."""

import asyncio
import json
import shlex
import os
from pathlib import Path
from threading import Lock

from .wire import LIMIT, frame, json_line, length, unpack

# uvloop's fork guard is process-wide, even across independent runner threads.
_spawn_lock = Lock()


def worker_command(python, root, module, *, gpu, host=None, arguments=()):
    if host is None and os.name == "nt":
        # Windows lacks env(1). Pass setup arguments separately from the bootstrap.
        bootstrap = (
            "import os,runpy,sys; root,gpu=sys.argv[1:3]; sys.path.insert(0,root); "
            "os.environ['CUDA_VISIBLE_DEVICES']=gpu; sys.argv=sys.argv[3:]; "
            "runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)"
        )
        return [str(python), "-u", "-c", bootstrap, str(root), str(gpu), module, *map(str, arguments)]
    argv = [
        "env",
        "-u",
        "PYTHONPATH",
        f"PYTHONPATH={root}",
        f"CUDA_VISIBLE_DEVICES={gpu}",
        str(python),
        "-u",
        "-m",
        module,
        *map(str, arguments),
    ]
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
        from roboareal.inference.launch import distributed_launch_keys

        env = os.environ.copy()
        for key in distributed_launch_keys(env) | {
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "ROBOAREAL_GATEWAY_TOKEN",
            "ROBOAREAL_AGENT_CONTEXT",
            "ROBOAREAL_SESSION_ID",
        }:
            env.pop(key, None)
        with self.log.open("ab") as stderr:
            self.process = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=stderr,
                limit=LIMIT,
                env=env,
            )
        return self

    async def exchange(self, action):
        async with asyncio.timeout(self.timeout):
            data = frame(action) if self.binary else json_line(action)
            self.sent += len(data)
            self.process.stdin.write(data)
            await self.process.stdin.drain()
            if self.binary:
                header = await self.process.stdout.readexactly(4)
                line = await self.process.stdout.readexactly(length(header))
            else:
                line = await self.process.stdout.readline()
            self.received += len(line) + (4 if self.binary else 0)
        if not line:
            raise ConnectionError(f"Simulator worker returned EOF. See {self.log}")
        response = unpack(line) if self.binary else json.loads(line)
        if "error" in response:
            raise RuntimeError(f"Simulator rejected a request: {response['error']}")
        return response

    async def __aexit__(self, *exc):
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.returncode is not None:
            return
        try:
            await asyncio.wait_for(self.process.wait(), 3)
        except TimeoutError:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
            await self.process.wait()


class WorkerClient:
    """Blocking facade for synchronous environment adapters and HTTP tool handlers.

    Each subprocess has one serial pipe and one owning event loop. A timed-out
    request invalidates the channel so its reply cannot be mistaken for a
    later session's observation.
    """

    def __init__(self, command, log, timeout, *, binary=False):
        from concurrent.futures import ThreadPoolExecutor
        from threading import RLock

        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.worker = SimulatorWorker(command, log, timeout, binary=binary)
        self.lock = RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-io")
        self.runner = asyncio.Runner()
        self.closed = False
        try:
            # Serialize only child creation. RPCs and simulator setup stay parallel.
            with _spawn_lock:
                self._run(self.worker.__aenter__())
        except BaseException:
            self._shutdown()
            raise

    def _run(self, coroutine):
        return self.executor.submit(self.runner.run, coroutine).result()

    def _shutdown(self):
        self.closed = True
        try:
            self.executor.submit(self.runner.close).result()
        finally:
            self.executor.shutdown()

    def exchange(self, payload):
        with self.lock:
            if self.closed:
                raise RuntimeError("Worker channel is closed")
            try:
                return self._run(self.worker.exchange(payload))
            except BaseException:
                self.close()
                raise

    def close(self):
        with self.lock:
            if not self.closed:
                try:
                    self._run(self.worker.__aexit__(None, None, None))
                finally:
                    self._shutdown()
