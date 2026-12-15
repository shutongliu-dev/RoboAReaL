"""Lossless content-addressed JSON fields for portable decision states.

Large fields are encoded separately so that changing one controller value does
not dirty a camera history or a simulator's PRNG state. Manifests never contain
file paths. Every page is verified before the full logical state is checked.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile
import zlib

from .backends.publication import sync_directory

PAGE_SIZE = 64 << 10
INLINE = 2048
MAGIC = b"RAS2"
FORMAT = "roboareal.pages.v1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def decompress(data, limit):
    """Bound decompression, including trailing and concatenated streams."""
    if limit < 1:
        raise ValueError("State exceeds transfer limit")
    decoder = zlib.decompressobj()
    try:
        result = decoder.decompress(data, limit + 1)
    except zlib.error as exc:
        raise ValueError("Corrupt compressed state") from exc
    if not decoder.eof or decoder.unused_data or len(result) > limit:
        raise ValueError("Invalid, truncated or oversized compressed state")
    return result


def split(frame):
    """Keep scalar fields inline. Page boundaries restart for every field."""
    inline, fields, pages = dict(frame), [], {}

    def encode(dst, key, value, path):
        data = canonical(value)
        if len(data) < INLINE:
            return
        refs = []
        for pos in range(0, len(data), PAGE_SIZE):
            chunk = data[pos:pos + PAGE_SIZE]
            ref = sha256(chunk).hexdigest()
            pages[ref] = chunk
            refs.append(ref)
        dst[key] = None
        fields.append([path, refs])

    for k, value in frame.items():
        if k == "physical" and isinstance(value, dict):
            inline[k] = dict(value)
            for name, part in value.items():
                if name == "physical" and isinstance(part, dict):
                    # EnvironmentProxy adapters may wrap a simulator in a
                    # second trajectory/controller envelope.
                    inline[k][name] = dict(part)
                    for attr, data in part.items():
                        encode(inline[k][name], attr, data, [k, name, attr])
                else:
                    encode(inline[k], name, part, [k, name])
        elif k == "observations" and isinstance(value, list) and value and isinstance(value[0], (dict, str)):
            # Repeated images remain identical even when their history position changes.
            inline[k] = list(value)
            for index, part in enumerate(value):
                encode(inline[k], index, part, [k, index])
            if not any(p[0][0] == k for p in fields):
                encode(inline, k, inline[k], [k])
        else:
            encode(inline, k, value, [k])
    return dict(format=FORMAT, inline=inline, fields=fields), pages


def references(manifest):
    return {ref for _, refs in manifest["fields"] for ref in refs}


def restore(manifest, read, *, limit):
    if manifest.get("format") != FORMAT:
        raise ValueError("Unsupported state page format")
    frame = manifest["inline"]
    if not isinstance(frame, dict):
        raise ValueError("Expected a state mapping")
    try:
        for path, refs in manifest["fields"]:
            if not isinstance(path, list) or not 1 <= len(path) <= 3 or not isinstance(refs, list) or not refs:
                raise ValueError("Invalid field reference")
            target = frame
            for part in path[:-1]:
                target = target[part]
            if target[path[-1]] is not None:
                raise ValueError("Duplicated state field reference")
            data = bytearray()
            for ref in refs:
                chunk = read(ref)
                limit -= len(chunk)
                if limit < 0:
                    raise ValueError("Decoded state exceeds limit")
                data.extend(chunk)
            target[path[-1]] = json.loads(data)
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Invalid state field reference") from error
    return frame


def page_path(root, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid physical page key")
    return Path(root) / (key + ".page")


def decode_page(key, data):
    raw = decompress(data, PAGE_SIZE)
    if sha256(raw).hexdigest() != key:
        raise ValueError("Physical page digest mismatch")
    return raw


def put_page(root, key, raw):
    """Return the compressed bytes reused and written by this call."""
    path = page_path(root, key)
    if not path.exists():
        data = zlib.compress(raw, 1)
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp = Path(tmp.name)
            try:
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                try:
                    path.hardlink_to(temp)
                    sync_directory(root)
                    return 0, len(data)
                except FileExistsError:
                    pass
            finally:
                temp.unlink(missing_ok=True)
    data = path.read_bytes()
    if decode_page(key, data) != raw:
        raise ValueError("State page collision")
    return len(data), 0


def pack(manifests, reader, known):
    """Length-delimited compressed pages. Only transmit each missing page once."""
    needed = set().union(*(references(m) for m in manifests)) - set(known)
    payload = [(key, reader(key)) for key in sorted(needed)]
    meta = canonical({"chain": manifests, "blocks": [[k, len(b)] for k, b in payload]})
    header = zlib.compress(meta, 1)
    return b"".join([MAGIC, struct.pack("!I", len(header)), header, *(b for _, b in payload)])


def unpack(payload, read_local, limit):
    """Decode without storing unverified pages, bounding aggregate expansion."""
    if len(payload) < 8 or len(payload) > limit or payload[:4] != MAGIC:
        raise ValueError("Invalid transfer envelope")
    offset = 8 + struct.unpack_from("!I", payload, 4)[0]
    if offset > len(payload):
        raise ValueError("Truncated transfer header")
    raw = decompress(payload[8:offset], limit)
    header = json.loads(raw)
    remaining = limit - len(raw)
    if not isinstance(header, dict) or not all(isinstance(header.get(k), list) for k in ("chain", "blocks")):
        raise ValueError("Invalid state transfer header")
    manifests = header["chain"]
    try:
        wanted = {key for manifest in manifests for key in references(manifest)}
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid page inventory") from exc
    if any(not isinstance(k, str) or not re.fullmatch("[a-f0-9]{64}", k) for k in wanted):
        raise ValueError("Invalid state page key")
    received = {}
    for key, size in header["blocks"]:
        if key not in wanted or key in received or type(size) is not int or size <= 0 or offset + size > len(payload):
            raise ValueError("Invalid state transfer block")
        received[key] = memoryview(payload)[offset:offset + size]
        offset += size
    if offset != len(payload):
        raise ValueError("Unexpected trailing state data")

    def read(key):
        nonlocal remaining
        data = decode_page(key, received[key]) if key in received else read_local(key)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Decoded transfer exceeds limit")
        return data

    return [restore(m, read, limit=remaining) for m in manifests]
