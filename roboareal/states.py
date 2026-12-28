"""Immutable, portable checkpoints at quiescent Agent decisions, independent of the trainer."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
import zlib

from .backends.publication import store_json
from . import state_pages
from .state_pages import canonical


def _version(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def validate(frame, key):
    if digest(frame) != key:
        raise ValueError("Invalid state digest or schema")
    validate_frame(frame)


def validate_frame(frame):
    if not isinstance(frame, dict) or frame.get("schema") != 1:
        raise ValueError("Invalid state digest or schema")
    for field in ("context", "rng", "physical", "tools", "contract", "node", "parent"):
        if field not in frame:
            raise ValueError(f"Checkpoint missing {field}")
    if not isinstance(frame["physical"], dict) or not isinstance(frame["tools"], dict):
        raise ValueError("Expected physical and tool state mappings")
    if frame["parent"] is not None and (
        not isinstance(frame["parent"], str) or not re.fullmatch("[0-9a-f]{64}", frame["parent"])
    ):
        raise ValueError("Invalid lineage reference")
    if not frame["contract"] or frame["physical"].get("terminal") or frame["tools"].get("pending"):
        raise ValueError("Snapshots require a live, quiescent decision boundary")
    if frame.get("pending_ops"):
        raise ValueError("Snapshots require all asynchronous operations to be quiescent")


class StateStore:
    """Independent forks read fresh copies. No pickle or host-side model references."""

    def __init__(self, root, *, cache_bytes=16 << 20, dedup=False, transfer_bytes=512 << 20):
        if cache_bytes < 0 or transfer_bytes <= 0:
            raise ValueError("Invalid cache or transfer budget")
        if dedup not in (False, True, "pages"):
            raise ValueError("Use dedup=false, true or 'pages'")
        self.dedup = dedup
        self.transfer_bytes = transfer_bytes
        self.page_stats = Counter()
        self.lock = RLock()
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

    def save(
        self,
        *,
        contract,
        node,
        physical,
        context,
        tools,
        rng,
        parent=None,
        controller=None,
        pending_ops=None,
        observations=None,
        policy_revision=None,
        trajectory_ref=None,
        metadata=None,
    ):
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
        # Omitting absent layers preserves legacy checkpoint keys.
        for key, value in (
            ("controller", controller),
            ("pending_ops", pending_ops),
            ("observations", observations),
            ("policy_revision", policy_revision),
            ("trajectory_ref", trajectory_ref),
            ("metadata", metadata),
        ):
            if value is not None:
                frame[key] = value
        validate_frame(frame)
        with self.lock:
            if parent and self.load(parent)["contract"] != contract:
                raise ValueError("Cannot change environment within a prefix")
            return self._put(frame, digest(frame))

    def _put(self, frame, key):
        """Persist a frame already checked by save or ingest."""
        try:
            metadata = frame
            if self.dedup == "pages":
                metadata, pages = state_pages.split(frame)
                for ref, raw in pages.items():
                    reused, written = state_pages.put_page(self.root, ref, raw)
                    self.shared_bytes += reused
                    self.page_stats["unique_writes"] += int(bool(written))
                    self.page_stats["reuses"] += int(bool(reused))
                    self.page_stats["written_bytes"] += written
            elif self.dedup:
                body = frame["physical"]
                ref = digest(body)
                blob = self.path(ref).with_suffix(".physical")
                try:
                    store_json(blob, body, immutable=True)
                except FileExistsError as error:
                    if digest(json.loads(blob.read_bytes())) != ref:
                        raise ValueError("Corrupt shared physical state") from error
                    self.shared_bytes += blob.stat().st_size
                metadata = {**frame, "physical": None, "blob": ref}
            store_json(self.path(key), metadata, immutable=True)
        except FileExistsError:
            self.load(key)
        return key

    def load(self, key):
        with self.lock:
            return self._load(key)

    def _load(self, key):
        path = self.path(key)
        version = _version(path)
        if key in self.cache:
            old, data, dependencies = self.cache.pop(key)
            for blob, previous in dependencies:
                try:
                    if _version(blob) != previous:
                        old = None
                        break
                except FileNotFoundError:
                    old = None
            if old == version:
                self.cache[key] = old, data, dependencies
                self.hits += 1
                return json.loads(data)
            self.used -= len(data)
        self.misses += 1
        data = path.read_bytes()
        frame = json.loads(data)
        dependencies = []
        if frame.get("format") == state_pages.FORMAT:

            def read_page(ref):
                file = state_pages.page_path(self.root, ref)
                dependencies.append((file, _version(file)))
                return state_pages.decode_page(ref, file.read_bytes())

            frame = state_pages.restore(frame, read_page, limit=self.transfer_bytes)
            data = canonical(frame)
        elif "blob" in frame:
            ref = frame.pop("blob")
            blob = self.path(ref).with_suffix(".physical")
            dependencies.append((blob, _version(blob)))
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
            self.cache[key] = version, data, dependencies
            self.used += len(data)
        return frame

    @contextmanager
    def pin(self, key):
        with self.lock:
            self.load(key)
            self.pins[key] += 1
        try:
            yield
        finally:
            with self.lock:
                self.pins[key] -= 1
                if not self.pins[key]:
                    del self.pins[key]

    def collect(self, retain):
        """Explicit single-owner sweep at a quiescent boundary. Keep ancestors and pins."""
        with self.lock:
            return self._sweep(retain)

    def _sweep(self, retain):
        live, blobs, pages = set(), set(), set()
        pending = list(retain) + list(self.pins)
        while pending:
            key = pending.pop()
            if key in live:
                continue
            state = self.load(key)
            live.add(key)
            if state["parent"]:
                pending.append(state["parent"])
            raw = json.loads(self.path(key).read_bytes())
            ref = raw.get("blob")
            if raw.get("format") == state_pages.FORMAT:
                pages.update(state_pages.references(raw))
            if ref:
                blobs.add(ref)
        removed = Counter()
        for suffix, keep in [(".json", live), (".physical", blobs), (".page", pages)]:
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
            pages=dict(self.page_stats),
        )

    def page_ids(self, keys):
        """Advertise verified, locally retained pages for a delta transfer."""
        refs = set()
        for key in keys:
            self.load(key)
            manifest = json.loads(self.path(key).read_bytes())
            if manifest.get("format") == state_pages.FORMAT:
                refs.update(state_pages.references(manifest))
        return refs

    def export(self, key, *, known=(), known_pages=None):
        """Migrate a decision and its missing ancestors. The caller can advertise
        immutable keys already retained on the destination to cut transfer cost.
        """
        with self.lock:
            return self._export(key, set(known), known_pages)

    def _export(self, key, known, known_pages):
        path, manifests = [], []
        current = key
        while current:
            row = self.load(current)
            path.append(row)
            if known_pages is not None:
                meta = json.loads(self.path(current).read_bytes())
                if meta.get("format") == state_pages.FORMAT:
                    manifests.append(meta)
            current = row["parent"]
            if current in known:
                break
        if len(manifests) == len(path):
            return state_pages.pack(
                manifests, lambda ref: state_pages.page_path(self.root, ref).read_bytes(), known_pages
            )
        payload = path[0] if len(path) == 1 else {"chain": path}
        return zlib.compress(canonical(payload))

    def ingest(self, key, payload):
        """Check the complete lineage before exposing the new leaf."""
        if len(payload) > self.transfer_bytes:
            raise ValueError("Transfer payload too large")
        with self.lock:
            return self._ingest(key, payload)

    def _ingest(self, key, payload):
        if payload[:4] == state_pages.MAGIC:

            def local(ref):
                try:
                    return state_pages.decode_page(ref, state_pages.page_path(self.root, ref).read_bytes())
                except FileNotFoundError as err:
                    raise ValueError("Missing advertised state page") from err

            path = state_pages.unpack(payload, local, self.transfer_bytes)
        else:
            decoded = json.loads(state_pages.decompress(payload, self.transfer_bytes))
            if not isinstance(decoded, dict):
                raise ValueError("Invalid state transfer")
            path = decoded.get("chain", [decoded])
        if not isinstance(path, list) or not path:
            raise ValueError("Empty transfer")
        cursor = key
        verified = []
        for row in path:
            validate(row, cursor)
            verified.append((cursor, row))
            if row["contract"] != path[0]["contract"]:
                raise ValueError("Cross-environment transfer")
            cursor = row["parent"]
        if cursor:
            if not self.path(cursor).exists() or self.load(cursor)["contract"] != path[0]["contract"]:
                raise ValueError("Missing or incompatible destination ancestor")
        for frame_key, row in reversed(verified):
            self._put(row, frame_key)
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
