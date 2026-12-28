"""Compare physical checkpoint formats on the same live, multistep robot prefixes."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import time

from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.states import StateStore, digest
from .env_adapter import ManiSkillWorkerAdapter


def measure(timings, fn, *args, **kwargs):
    start = time.perf_counter_ns()
    result = fn(*args, **kwargs)
    timings.append((time.perf_counter_ns() - start) / 1e6)
    return result


def state_fields(env, obs, node, history):
    snap = env.snapshot()
    return dict(
        contract=env.contract,
        physical=snap["physical"],
        context=[node],
        tools=dict(fixture=snap["fixture"], success=snap["success"]),
        rng=dict(policy_seed=snap["physical"]["seed"]),
        node=node,
        observations=history.copy(),
        controller={"tcp": obs["tcp"]},
        policy_revision=0,
        trajectory_ref=f"{env.task}/{snap['physical']['seed']}/{node}",
    )


def capture(env, seeds):
    states, suffixes, prefix_ms = [], [], []
    for task, sign in [("PushCube-v1", 1), ("PullCube-v1", -1)]:
        for seed in seeds:
            obs = env.reset(seed, dict(task=task))
            x, y, z = obs["fixture"]
            actions = [
                dict(target=[x, y, z + 0.125], speed=0.85, steps=11),
                dict(target=[x, y, z], speed=0.85, steps=10),
            ]
            history = [obs["image"]]
            timings = []
            parent = None
            for stage, action in zip(["hover", "contact_ready"], actions, strict=True):
                obs = measure(timings, env.step, action)
                if obs["terminated"]:
                    raise RuntimeError("Reset prefix ended unexpectedly")
                history.append(obs["image"])
                states.append((parent, state_fields(env, obs, stage, history)))
                parent = len(states) - 1
            prefix_ms.append(sum(timings))
            pos = list(obs["tcp"])
            pos[0] += 0.06 * sign
            motion = dict(target=pos, speed=0.52, steps=5)
            next_obs = env.step(motion)
            suffixes.append((parent, actions, motion, next_obs, env.snapshot()["physical"]))
    return states, suffixes, prefix_ms


def measure_format(root, states, name, mode, include_images):
    source = StateStore(root / name / "from", dedup=mode, cache_bytes=0)
    receiver = StateStore(root / name / "to", dedup=mode)
    ids, known, pages = [], set(), set()
    stats = Counter()
    timings = {k: [] for k in ("save", "cold_load", "export", "ingest", "inventory")}
    for parent, state in states:
        fields = dict(state)
        if not include_images:
            del fields["observations"]
        key = measure(
            timings["save"], source.save, **fields, parent=ids[parent] if parent is not None else None
        )
        ids.append(key)
        measure(timings["cold_load"], source.load, key)
        wire = measure(
            timings["export"], source.export, key, known=known, known_pages=pages if mode == "pages" else None
        )
        measure(timings["ingest"], receiver.ingest, key, wire)
        if digest(receiver.load(key)) != key:
            raise RuntimeError("Transfer changed the logical state")
        known.add(key)
        if mode == "pages":
            pages.update(measure(timings["inventory"], receiver.page_ids, [key]))
        stats["payload_bytes"] += len(wire)

    files = list(source.root.iterdir())
    stats.update(
        files=len(files),
        stored_bytes=sum(p.stat().st_size for p in files),
        # Retain a per-destination inventory. Send the digest once per new page.
        new_page_receipt_bytes=32 * len(pages),
    )
    stats["wire_plus_receipts_bytes"] = stats["payload_bytes"] + stats["new_page_receipt_bytes"]
    return (
        dict(
            **stats,
            timings_ms={k: dict(**percentiles(v), total=sum(v)) for k, v in timings.items() if v},
            pages=source.cache_stats()["pages"],
        ),
        ids,
        receiver,
    )


def max_diff(actual, expected):
    return max(abs(x - y) for a, e in zip(actual, expected, strict=True) for x, y in zip(a, e, strict=True))


def verify(env, stores, suffixes):
    # A snapshot can preserve every exposed tensor without reconstructing the
    # solver's internal contact state. Compare the very next action, too.
    modes = ("plain", "pages", "hover_then_lower", "replay", "replay_repeat")
    timings = {mode: [] for mode in modes}
    records = {mode: [] for mode in modes}
    for case, (index, actions, motion, expected, expected_end) in enumerate(suffixes):
        paired = {}
        for mode in modes[case % len(modes) :] + modes[: case % len(modes)]:
            store, ids = stores["plain" if mode == "plain" else "pages"]
            state = store.load(ids[index])
            start = time.perf_counter_ns()
            if mode.startswith("replay"):
                env.reset(state["physical"]["seed"], dict(task=state["contract"]["task"]))
                for action in actions:
                    env.step(action)
            else:
                initial = store.load(ids[index - 1]) if mode == "hover_then_lower" else state
                receipt = env.restore(
                    dict(contract=initial["contract"], physical=initial["physical"], **initial["tools"])
                )
                if not receipt["verified"]:
                    raise RuntimeError("Worker refused restore")
                if mode == "hover_then_lower":
                    env.step(actions[-1])
            timings[mode].append((time.perf_counter_ns() - start) / 1e6)
            before = env.observe()
            snapshot = env.snapshot()["physical"]
            actual = env.step(motion)
            final = env.snapshot()["physical"]
            row = dict(
                case=state["trajectory_ref"],
                restore_abs=max_diff(snapshot["vector"], state["physical"]["vector"]),
                restored_image_identical=before["image"] == state["observations"][-1],
                rng_identical=digest(snapshot["rng"]) == digest(state["physical"]["rng"]),
                tcp_abs=max_diff([actual["tcp"]], [expected["tcp"]]),
                suffix_state_abs=max_diff(final["vector"], expected_end["vector"]),
                suffix_reward_abs=abs(actual["last_reward"] - expected["last_reward"]),
                suffix_image_identical=actual["image"] == expected["image"],
                outcome_equal=all(actual[k] == expected[k] for k in ("success", "terminated", "step")),
            )
            row["verified"] = (
                row["outcome_equal"]
                and row["rng_identical"]
                and max(row["restore_abs"], row["tcp_abs"], row["suffix_reward_abs"]) < 2e-5
            )
            row["physical_identical"] = digest(final) == digest(expected_end)
            records[mode].append(row)
            paired[mode] = digest([snapshot, actual, final])
        for left, right in (("plain", "pages"), ("replay", "replay_repeat")):
            records[left][-1]["pair_identical"] = paired[left] == paired[right]
    result = {
        mode: dict(
            restore_ms=percentiles(timings[mode]),
            rows=rows,
            verified=sum(r["verified"] for r in rows),
            exact=sum(r["physical_identical"] for r in rows),
        )
        for mode, rows in records.items()
    }
    return result


def run(args):
    args.output.mkdir(parents=True)
    report = dict(
        seeds=args.seeds,
        tasks=["PushCube-v1", "PullCube-v1"],
        physics="cpu",
        distinct_render_gpus=args.gpus[0] != args.gpus[1],
        repeats=args.repeats,
        fresh_scene=args.fresh_scene or args.verified_replay,
        verified_replay=args.verified_replay,
    )
    with ExitStack() as stack:

        def open_sim(index):
            env = ManiSkillWorkerAdapter(
                python=args.python,
                root=Path(__file__).resolve().parents[2],
                gpu=args.gpus[index],
                log_path=args.output / f"worker-{index}.log",
                fresh_scene=args.fresh_scene,
                verified_replay=args.verified_replay,
            )
            stack.callback(env.close)
            return env

        source = open_sim(0)
        states, suffixes, prefix_ms = capture(source, args.seeds)
        report.update(
            states=len(states),
            continuous_step_ms=percentiles(prefix_ms),
            distinct_rng=len({digest(s["physical"]["rng"]) for _, s in states}),
        )
        print("Captured", len(states), "physical states", flush=True)
        formats = [("plain", False), ("whole", True), ("pages", "pages")]
        stores = {}
        for view in ("state_only", "with_history"):
            trials = []
            for i in range(args.repeats):
                trial, expected_keys = {}, None
                order = formats[i % 3 :] + formats[: i % 3]
                for name, mode in order:
                    stats, ids, receiver = measure_format(
                        args.output / view / str(i), states, name, mode, include_images=view == "with_history"
                    )
                    if expected_keys is not None and ids != expected_keys:
                        raise RuntimeError("Encoding changed the logical state identities")
                    expected_keys = ids
                    trial[name] = stats
                    if view == "with_history" and i == 0:
                        stores[name] = (receiver, ids)
                trials.append(trial)
            report[view] = trials
        report["continuation"] = verify(open_sim(1), stores, suffixes)
        store_json(args.output / "comparison.json", report)
        for name, info in report["continuation"].items():
            print(name, "verified", info["verified"], "exact", info["exact"], "/", len(suffixes), flush=True)
        if not all(row["pair_identical"] for row in report["continuation"]["plain"]["rows"]):
            raise RuntimeError("Page encoding equivalence failed. See comparison.json")
        if not all(
            row["pair_identical"] and row["verified"] for row in report["continuation"]["replay"]["rows"]
        ):
            raise RuntimeError("Replay failed. See comparison.json")
        if args.verified_replay and any(
            not row["physical_identical"] or not row["suffix_image_identical"]
            for mode in report["continuation"].values()
            for row in mode["rows"]
        ):
            raise RuntimeError("Verified control replay changed the suffix")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(17, 25)))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fresh-scene", action="store_true", help="Rebuild the simulator on each reset")
    parser.add_argument(
        "--verified-replay", action="store_true", help="Rebuild and replay the physical controls"
    )
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or args.repeats <= 0:
        parser.error("Expected distinct reset seeds and a positive repeat count")
    run(args)
