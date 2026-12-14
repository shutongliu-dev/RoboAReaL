"""Immutable, portable checkpoints at quiescent Agent decisions, independent of the trainer."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import zlib

from .backends.publication import store_json


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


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
    if frame.get("pending_ops"):
        raise ValueError("Snapshots require all asynchronous operations to be quiescent")


class StateStore:
    """Independent forks read fresh copies. No pickle or host-side model references."""

    def __init__(self, root, *, cache_bytes=16 << 20, dedup=False):
        if cache_bytes < 0:
            raise ValueError("Negative cache size")
        self.dedup = dedup
        self.pins = Counter()
        self.shared_bytes = 0
        self.limit, self.used = cache_bytes, 0
        self.cache = OrderedDict()
        self.hits = self.misses = self.evictions = 0
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)

    def path(self, key):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid physical state key")
        return self.root / (key + ".json")

    def save(self, *, contract, node, physical, context, tools, rng, parent=None,
             controller=None, pending_ops=None, observations=None, policy_revision=None,
             trajectory_ref=None, metadata=None):
        if parent and self.load(parent)["contract"] != contract:
            raise ValueError("Cannot change environment within a prefix")
        frame = dict(
            schema=1,
            contract=contract,
            node=node,
            physical=physical,
            context=context,
            tools=tools,
            rng=rng,
            parent=parent,
        )
        # Optional layers keep the original schema-1 frame digest unchanged when
        # omitted and let PhysicalStateVirtualizer persist complete Level 2 state.
        for key, value in (("controller", controller), ("pending_ops", pending_ops),
                           ("observations", observations), ("policy_revision", policy_revision),
                           ("trajectory_ref", trajectory_ref), ("metadata", metadata)):
            if value is not None:
                frame[key] = value
        return self._put(frame, digest(frame))

    def _put(self, frame, key):
        validate(frame, key)
        try:
            metadata = frame
            if self.dedup:
                body = frame["physical"]
                ref = digest(body)
                blob = self.path(ref).with_suffix(".physical")
                try:
                    store_json(blob, body, immutable=True)
                except FileExistsError:
                    if digest(json.loads(blob.read_bytes())) != ref:
                        raise ValueError("Corrupt shared physical state")
                    self.shared_bytes += blob.stat().st_size
                metadata = {**frame, "physical": None, "blob": ref}
            store_json(self.path(key), metadata, immutable=True)
        except FileExistsError:
            self.load(key)
        return key

    def load(self, key):
        path = self.path(key)
        stat = path.stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key in self.cache:
            old, data, blob_version = self.cache.pop(key)
            if blob_version:
                blob, previous = blob_version
                try:
                    current = blob.stat()
                    if (current.st_ino, current.st_size, current.st_mtime_ns) != previous:
                        old = None
                except FileNotFoundError:
                    old = None
            if old == version:
                self.cache[key] = old, data, blob_version
                self.hits += 1
                return json.loads(data)
            self.used -= len(data)
        self.misses += 1
        data = path.read_bytes()
        frame = json.loads(data)
        blob_version = None
        if "blob" in frame:
            ref = frame.pop("blob")
            blob = self.path(ref).with_suffix(".physical")
            stat = blob.stat()
            blob_version = (blob, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
            frame["physical"] = json.loads(blob.read_bytes())
            if digest(frame["physical"]) != ref:
                raise ValueError("Physical blob mismatch")
            data = canonical(frame)
        validate(frame, key)
        if len(data) <= self.limit:
            while self.used + len(data) > self.limit:
                _, (_, removed, _) = self.cache.popitem(last=False)
                self.used -= len(removed)
                self.evictions += 1
            self.cache[key] = version, data, blob_version
            self.used += len(data)
        return frame

    @contextmanager
    def pin(self, key):
        self.load(key)
        self.pins[key] += 1
        try:
            yield
        finally:
            self.pins[key] -= 1
            if not self.pins[key]:
                del self.pins[key]

    def collect(self, retain):
        """Explicit single-owner sweep at a quiescent boundary. Keep ancestors and pins."""
        live, blobs = set(), set()
        pending = list(retain) + list(self.pins)
        while pending:
            key = pending.pop()
            if key in live:
                continue
            state = self.load(key)
            live.add(key)
            if state["parent"]:
                pending.append(state["parent"])
            ref = json.loads(self.path(key).read_bytes()).get("blob")
            if ref:
                blobs.add(ref)
        removed = Counter()
        for suffix, keep in [(".json", live), (".physical", blobs)]:
            for path in self.root.glob("*" + suffix):
                key = path.stem
                if key in keep or not re.fullmatch("[0-9a-f]{64}", key):
                    continue
                removed["bytes"] += path.stat().st_size
                removed[suffix] += 1
                path.unlink()
                if suffix == ".json":
                    path.with_suffix(".blocked").unlink(missing_ok=True)
                    if key in self.cache:
                        self.used -= len(self.cache.pop(key)[1])
        return dict(removed)

    def cache_stats(self):
        return dict(
            bytes=self.used,
            budget=self.limit,
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            entries=len(self.cache),
            shared_bytes=self.shared_bytes,
        )

    def export(self, key, *, known=()):
        """Migrate a decision and its missing ancestors. The caller can advertise
        immutable keys already retained on the destination to cut transfer cost.
        """
        known = set(known)
        path = []
        current = key
        while current:
            row = self.load(current)
            path.append(row)
            current = row["parent"]
            if current in known:
                break
        payload = path[0] if len(path) == 1 else {"chain": path}
        return zlib.compress(canonical(payload))

    def ingest(self, key, payload):
        """Check the complete lineage before exposing the new leaf."""
        decoded = json.loads(zlib.decompress(payload))
        path = decoded.get("chain", [decoded])
        if not path:
            raise ValueError("Empty transfer")
        cursor = key
        for row in path:
            validate(row, cursor)
            if row["contract"] != path[0]["contract"]:
                raise ValueError("Cross-environment transfer")
            cursor = row["parent"]
        if cursor:
            if not self.path(cursor).exists() or self.load(cursor)["contract"] != path[0]["contract"]:
                raise ValueError("Missing or incompatible destination ancestor")
        for row in reversed(path):
            self._put(row, digest(row))
        return key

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
