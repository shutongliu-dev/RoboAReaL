"""Least estimated time to completion across identical immutable policy replicas."""
from contextlib import contextmanager
import threading
import time


class ReplicaPool:
    def __init__(self, ports):
        if not ports or len(ports) != len(set(ports)):
            raise ValueError("Expected distinct inference ports")
        self.lock = threading.Lock()
        self.services = {port: dict(pending=0, calls=0, failures=0, latency=0.) for port in ports}

    @contextmanager
    def lease(self):
        with self.lock:
            # Send simultaneous arrivals to all idle services before queueing.
            def score(p):
                x = self.services[p]
                return (x["pending"] > 0, (x["pending"]+1)*(x["latency"] or .001), x["calls"])
            port = min(self.services, key=score)
            stats = self.services[port]
            stats["pending"] += 1
        start = time.monotonic()
        ok = False
        try:
            yield port
            ok = True
        finally:
            duration = time.monotonic()-start
            with self.lock:
                stats["pending"] -= 1
                stats["calls"] += 1
                stats["failures"] += int(not ok)
                stats["latency"] = (.8*stats["latency"] + .2*duration if stats["latency"] else duration)
