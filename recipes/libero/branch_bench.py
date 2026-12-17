"""Pair native state transfer with real contact continuations and reset/replay."""

import argparse
import copy
from contextlib import ExitStack
from pathlib import Path
import sys
import time

from roboareal.backends.publication import store_json
from roboareal.backends.wire import frame
from roboareal.metrics import percentiles
from roboareal.states import digest

from .env_adapter import LiberoAdapter
from .worker import SPATIAL


def timed(fn, *params):
    start = time.perf_counter_ns()
    result = fn(*params)
    return result, (time.perf_counter_ns() - start) / 1e6


def load_demo(root, task, index):
    import h5py

    with h5py.File(root / (task + "_demo.hdf5"), mode="r") as data:
        demo = data[f"data/demo_{index}"]
        return demo["states"][0].tolist(), demo["actions"][:].tolist()


def read_demo(root, task, index):
    initial, controls = load_demo(root, task, index)
    # Cut during the grasp, not at the final success label. The benchmark
    # checks *actual* finger contact in our simulator separately.
    closed = [i for i, control in enumerate(controls) if control[-1] > 0]
    if not closed:
        raise ValueError("No close-gripper control in this demonstration")
    cut = (closed[0] + closed[-1]) // 2
    return initial, controls[:cut], controls[cut:]


def play(env, commands, chunk):
    observations = []
    for i in range(0, len(commands), chunk):
        obs = env.step(commands[i:i + chunk])
        observations.append(obs)
        if obs["terminated"]:
            break
    if not observations:
        raise ValueError("Expected a non-empty action sequence")
    return observations


def continuation(env, suffix, chunk):
    frames = play(env, suffix, chunk)
    end = env.snapshot()
    return dict(observations=digest(frames), end=digest(end), success=frames[-1]["success"],
                terminal=frames[-1]["terminated"], steps=frames[-1]["step"],
                contacts=end["physical"]["gripper_contacts"])


def trial(source, target, task, demo, args):
    origin, prefix, suffix = read_demo(args.data, task, demo)

    def replay(env):
        env.reset(demo, {"initial": origin})
        return play(env, prefix, args.chunk)[-1]

    obs, prefix_ms = timed(replay, source)
    if obs["terminated"]:
        raise ValueError("The source reached terminal before the split")
    state, save_ms = timed(source.snapshot)
    expected = continuation(source, suffix, args.chunk)
    observations = digest(obs)
    key = digest(state)
    record = dict(task=task, demo=demo, prefix=len(prefix), suffix=len(suffix), state=key, expected=expected,
                  wire_bytes=len(frame(state)), prefix_ms=prefix_ms, snapshot_ms=save_ms,
                  grip_steps=state["physical"]["gripper_contacts"], paths={})

    def check(env, path, ablate=None):
        candidate = copy.deepcopy(state) if ablate else state
        if ablate:
            ablate(candidate["physical"])

        def prepare():
            if path == "replay":
                return replay(env)
            env.restore(candidate)
            return env.observe()

        current, elapsed = timed(prepare)
        restored = env.snapshot()
        actual, tail_ms = timed(continuation, env, suffix, args.chunk)
        record["paths"][path] = dict(prepare_ms=elapsed, suffix_ms=tail_ms,
                                     observation=observations == digest(current), start=key == digest(restored),
                                     end=expected["end"] == actual["end"],
                                     frames=expected["observations"] == actual["observations"],
                                     success=actual["success"], actual_steps=actual["steps"])

    # Change the receiving state first to expose un-restored mutable fields.
    target.reset(1000 + demo)
    for name in (("resident", "migration", "replay") if demo % 2 == 0 else ("replay", "migration", "resident")):
        check(source if name == "resident" else target, name)
    if args.controls:
        def reset_hand(s):
            s["gripper"] = [0.] * len(s["gripper"])

        check(target, "no_gripper_memory", reset_hand)
    return record


def aggregate(records):
    def tally(name):
        values = [row["paths"][name] for row in records]
        return dict(exact=sum(all(v[k] for k in ("start", "observation", "end", "frames")) for v in values),
                    final_state=sum(v["end"] for v in values), frames=sum(v["frames"] for v in values),
                    succeeded=sum(v["success"] for v in values),
                    prepare_ms=percentiles(v["prepare_ms"] for v in values),
                    with_snapshot_ms=percentiles(v["prepare_ms"] + (0 if name == "replay" else row["snapshot_ms"])
                                                for row, v in zip(records, values)))

    return dict(cases=len(records), with_contact=sum(row["grip_steps"] > 0 for row in records),
                source_success=sum(row["expected"]["success"] for row in records),
                snapshot_ms=percentiles(row["snapshot_ms"] for row in records),
                paths={name: tally(name) for name in records[0]["paths"]})


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("data", type=Path, help="LIBERO datasets directory with libero_spatial/*.hdf5")
    opts.add_argument("output", type=Path)
    opts.add_argument("--gpus", type=int, nargs=2, required=True)
    opts.add_argument("--python", default=sys.executable)
    opts.add_argument("--demos", type=int, nargs="+", default=list(range(8)))
    opts.add_argument("--chunk", type=int, default=10)
    opts.add_argument("--controls", action="store_true", help="Also run the gripper-memory negative control")
    args = opts.parse_args()
    if not 1 <= args.chunk <= 100 or len(set(args.demos)) != len(args.demos) or min(args.demos) < 0:
        opts.error("Use distinct nonnegative demonstration indices and 1..100 actions per chunk")
    args.output.mkdir(parents=True)
    records, cold = [], []
    for task in SPATIAL:
        with ExitStack() as scope:
            workers = []
            for i, gpu in enumerate(args.gpus):
                start = time.perf_counter_ns()
                env = LiberoAdapter(python=args.python, task=task, gpu=gpu, log_path=args.output / f"env-{i}.log")
                scope.callback(env.close)
                env.reset(400 + i)
                cold.append((time.perf_counter_ns() - start) / 1e6)
                workers.append(env)
            for i in args.demos:
                item = trial(*workers, task, i, args)
                records.append(item)
                summary = aggregate(records)
                store_json(args.output / "data.json",
                           dict(chunk=args.chunk, cold_ms=cold, summary=summary, cases=records))
                print(len(records), task, i, item["grip_steps"], item["expected"]["success"],
                      summary["paths"]["migration"]["exact"], flush=True)
    if any(summary["paths"][k]["exact"] != len(records) for k in ("resident", "migration")):
        raise SystemExit("Continuation diverged. See the per-case checks in data.json")


if __name__ == "__main__":
    main()
