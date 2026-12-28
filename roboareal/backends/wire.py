"""Optional framed MessagePack transport. Large local RGB frames can bypass RPC."""

import json
import struct

LIMIT = 8 << 20


def json_line(obj):
    data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(data) > LIMIT:
        raise ValueError("Worker message too large")
    return data


def lines(stream):
    while data := stream.readline(LIMIT + 1):
        if len(data) > LIMIT or not data.endswith(b"\n"):
            raise ValueError("Truncated or oversized JSON message")
        yield json.loads(data)


def frame(obj):
    import msgpack

    data = msgpack.packb(obj, use_bin_type=True)
    if len(data) > LIMIT:
        raise ValueError("Worker response too large")
    return struct.pack("!I", len(data)) + data


def length(header):
    (n,) = struct.unpack("!I", header)
    if not 0 < n <= LIMIT:
        raise ValueError("Invalid worker payload size")
    return n


def unpack(data):
    import msgpack

    return msgpack.unpackb(data, raw=False)


def requests(stream):
    while header := stream.read(4):
        if len(header) != 4:
            raise EOFError("Truncated worker frame header")
        size = length(header)
        data = stream.read(size)
        if len(data) != size:
            raise EOFError("Truncated worker frame")
        yield unpack(data)
