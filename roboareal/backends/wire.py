"""Optional framed MessagePack transport. Large local RGB frames can bypass RPC."""
import struct

LIMIT = 8 << 20


def frame(obj):
    import msgpack
    data = msgpack.packb(obj, use_bin_type=True)
    if len(data) > LIMIT:
        raise ValueError("Worker response too large")
    return struct.pack("!I",len(data))+data


def length(header):
    n, = struct.unpack("!I",header)
    if not 0 < n <= LIMIT:
        raise ValueError("Invalid worker payload size")
    return n


def unpack(data):
    import msgpack
    return msgpack.unpackb(data,raw=False)


def requests(stream):
    while header := stream.read(4):
        yield unpack(stream.read(length(header)))
