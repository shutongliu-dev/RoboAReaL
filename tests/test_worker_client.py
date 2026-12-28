"""Environment RPC conformance with a real child process."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
from threading import Barrier, Lock
import unittest
from unittest.mock import patch

from roboareal.backends.worker import WorkerClient

ECHO = """
import json, sys, time
from roboareal.backends.wire import requests, frame
binary = sys.argv[-1] == "binary"
stream = sys.stdin.buffer
incoming = requests(stream) if binary else (json.loads(line) for line in stream)
for i, data in enumerate(incoming):
    if data.get("exit"):
        break
    if data.get("late"):
        time.sleep(.25)
    answer = dict(data, idx=i)
    sys.stdout.buffer.write(frame(answer) if binary else (json.dumps(answer) + "\\n").encode())
    sys.stdout.buffer.flush()
"""


class WorkerClientTests(unittest.TestCase):
    def connect(self, binary=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cmd = [sys.executable, "-u", "-c", ECHO, "binary" if binary else "text"]
        self.log = Path(tmp.name) / "logs" / "sim.log"
        client = WorkerClient(cmd, self.log, 10, binary=binary)
        self.addCleanup(client.close)
        return client

    def roundtrip(self, binary):
        client = self.connect(binary)
        with ThreadPoolExecutor(max_workers=8) as pool:
            values = list(pool.map(client.exchange, [dict(payload=i) for i in range(50)]))
        self.assertEqual([v["payload"] for v in values], list(range(50)))
        self.assertEqual(sorted(v["idx"] for v in values), list(range(50)))
        self.assertGreater(client.worker.received, client.worker.sent)
        client.close()
        self.assertIsNotNone(client.worker.process.returncode)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            client.exchange({})

    def test_json(self):
        self.roundtrip(False)

    def test_concurrent_clients_serialize_spawn_across_loops(self):
        # Model uvloop's process-wide fork guard without requiring uvloop in CI.
        spawn = asyncio.create_subprocess_exec
        guard = Lock()
        ready = Barrier(6, timeout=10)
        cmd = [sys.executable, "-u", "-c", ECHO, "text"]

        async def guarded_spawn(*args, **kwargs):
            if not guard.acquire(blocking=False):
                raise RuntimeError("overlapping process creation")
            try:
                await asyncio.sleep(0.01)
                return await spawn(*args, **kwargs)
            finally:
                guard.release()

        def run(i):
            ready.wait()
            client = WorkerClient(cmd, Path(tmp) / f"{i}.log", 10)
            try:
                return client.exchange({"payload": i})
            finally:
                client.close()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(asyncio, "create_subprocess_exec", guarded_spawn),
        ):
            with ThreadPoolExecutor(max_workers=6) as pool:
                replies = list(pool.map(run, range(6)))
        self.assertEqual(replies, [dict(payload=i, idx=0) for i in range(6)])

    @unittest.skipUnless(find_spec("msgpack"), "install msgpack for binary workers")
    def test_binary(self):
        self.roundtrip(True)

    def test_late_reply_cannot_leak_across_episodes(self):
        client = self.connect()
        self.assertEqual(client.exchange({})["idx"], 0)
        client.worker.timeout = 0.05
        with self.assertRaises(TimeoutError):
            client.exchange({"late": True})
        self.assertIsNotNone(client.worker.process.returncode)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            client.exchange({"session": 2})

    def test_broken_worker_is_reaped(self):
        client = self.connect()
        with self.assertRaisesRegex(OSError, "worker returned EOF"):
            client.exchange({"exit": True})
        self.assertTrue(client.closed)
        self.assertIsNotNone(client.worker.process.returncode)
