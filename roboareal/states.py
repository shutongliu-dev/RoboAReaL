"""Immutable, portable checkpoints at quiescent Agent decisions, independent of the trainer."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import re
import zlib

from .backends.publication import store_json


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def validate(frame, key):
    if not isinstance(frame, dict) or digest(frame) != key or frame.get("schema") != 1:
        raise ValueError("Invalid state digest or schema")
    for field in ("context", "rng", "physical", "tools", "contract", "node", "parent"):
        if field not in frame:
            raise ValueError(f"Checkpoint missing {field}")
    if not frame["contract"] or frame["physical"].get("terminal") or frame["tools"].get("pending"):
        raise ValueError("Snapshots require a live, quiescent decision boundary")


class StateStore:
    """Independent forks read fresh copies. No pickle or host-side model references."""

    def __init__(self, root, *, cache_bytes=16 << 20):
        if cache_bytes < 0:
            raise ValueError("Negative cache size")
        self.limit, self.used = cache_bytes, 0
        self.cache = OrderedDict()
        self.hits = self.misses = self.evictions = 0
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)

    def path(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid physical state key")
        return self.root / (key + ".json")

    def save(self, *, contract, node, physical, context, tools, rng, parent=None):
        if parent and self.load(parent)["contract"] != contract:
            raise ValueError("Cannot change environment within a prefix")
        frame = dict(schema=1, contract=contract, node=node, physical=physical, context=context,
                     tools=tools, rng=rng, parent=parent)
        return self._put(frame, digest(frame))

    def _put(self, frame, key):
        validate(frame, key)
        try:
            store_json(self.path(key), frame, immutable=True)
        except FileExistsError:
            self.load(key)
        return key

    def load(self, key):
        path = self.path(key)
        stat = path.stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key in self.cache:
            old, data = self.cache.pop(key)
            if old == version:
                self.cache[key] = old, data
                self.hits += 1
                return json.loads(data)
            self.used -= len(data)
        self.misses += 1
        data = path.read_bytes()
        frame = json.loads(data)
        validate(frame, key)
        if len(data) <= self.limit:
            while self.used + len(data) > self.limit:
                _, (_, removed) = self.cache.popitem(last=False)
                self.used -= len(removed)
                self.evictions += 1
            self.cache[key] = version, data
            self.used += len(data)
        return frame

    def cache_stats(self):
        return dict(bytes=self.used, budget=self.limit, hits=self.hits, misses=self.misses,
                    evictions=self.evictions, entries=len(self.cache))

    def export(self, key):
        return zlib.compress(canonical(self.load(key)))

    def ingest(self, key, payload):
        return self._put(json.loads(zlib.decompress(payload)), key)

    def quarantine(self, key, reason):
        """Local admission policy, separate from immutable state content."""
        self.load(key)
        store_json(self.path(key).with_suffix(".blocked"), {"reason": reason})

    def allowed(self, key):
        return not self.path(key).with_suffix(".blocked").exists()

    async def restore(self, worker, key, *, branch_seed=None, cached=False):
        if not self.allowed(key):
            raise ValueError("Unstable checkpoint requires full prefix execution")
        frame = self.load(key)
        ack = await worker.exchange(dict(op="restore", state=None if cached else frame, key=key))
        if ack["key"] != key or ack["contract"] != frame["contract"] or not ack["verified"]:
            raise ValueError("Worker did not restore the requested checkpoint")
        # Sampling randomness is private to a branch. Never change simulator RNG on fork.
        if branch_seed is not None:
            frame["rng"]["policy_seed"] = branch_seed
        return frame, ack
