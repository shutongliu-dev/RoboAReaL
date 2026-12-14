"""Measure codec costs on real immutable frames without changing checkpoint identity."""

import argparse
import json
from pathlib import Path
import statistics
import time

from roboareal.states import StateStore, canonical
from roboareal.backends.wire import frame, unpack


def measure(root, iterations):
    store = StateStore(root)
    keys = [p.stem for p in sorted(root.glob("*.json")) if len(p.stem) == 64][:64]
    frames = [store.load(k) for k in keys]
    if not frames or iterations < 1:
        raise ValueError("Supply a populated state store and positive iterations")
    codecs = {
        "json": (lambda x: json.dumps(x, allow_nan=False).encode(), json.loads),
        "msgpack": (frame, lambda x: unpack(x[4:])),
    }
    try:
        import orjson

        codecs["orjson"] = (orjson.dumps, orjson.loads)
    except ImportError:
        pass
    result = {}
    for name, (encode, decode) in codecs.items():
        buffers = list(map(encode, frames))
        if any(canonical(decode(b)) != canonical(f) for b, f in zip(buffers, frames, strict=True)):
            raise ValueError("Lossy codec " + name)
        info = dict(mean_bytes=statistics.mean(map(len, buffers)), n=len(frames), iterations=iterations)
        for label, fn, items in [("encode_us", encode, frames), ("decode_us", decode, buffers)]:
            timings = []
            for _ in range(iterations):
                start = time.perf_counter_ns()
                for item in items:
                    fn(item)
                timings.append((time.perf_counter_ns() - start) / len(items) / 1000)
            info[label] = statistics.median(timings)
        result[name] = info
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", type=Path)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(measure(args.states, args.iterations), indent=2))
