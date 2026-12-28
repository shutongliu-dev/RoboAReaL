"""Pair JSON and MessagePack on one renderer, then migrate to a second process."""

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

from roboareal.backends.environment import EnvironmentWorker, WorkerTarget
from roboareal.backends.publication import store_json
from roboareal.states import digest

from .demonstrations import read_demo
from .fault_bench import execute
from .worker import SPATIAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", type=int, nargs=2, required=True)
    parser.add_argument("--demos", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    modes = ["json", "msgpack"]
    results = []
    with ExitStack() as stack:

        def launch(slot, mode, gpu):
            target = WorkerTarget(args.python, str(Path(__file__).resolve().parents[2]), transport=mode)
            worker = EnvironmentWorker(
                "recipes.libero.worker:environment", slot, gpu, target, args.output / f"{slot}.log"
            )
            stack.callback(worker.close)
            return worker

        clients = {m: launch(i, m, args.gpus[0]) for i, m in enumerate(modes)}
        receiver = launch(2, "msgpack", args.gpus[1])
        for i, demo in enumerate(args.demos):
            data = read_demo(args.data, SPATIAL[0], demo)
            order = list(reversed(modes)) if i % 2 else modes
            paired = {mode: execute(clients[mode], demo, data) for mode in order}
            results.append(dict(demo=demo, exact=paired["json"] == paired["msgpack"], **paired["json"]))
        # Sample the RPC profile before the asymmetric extra migration test.
        rpc = {k: w.metrics.profile() for k, w in clients.items()}
        initial, prefix, suffix = read_demo(args.data, SPATIAL[0], args.demos[0])
        sender = clients["json"]
        sender.reset(args.demos[0], {"initial": initial})
        contact = sender.step(prefix)
        snapshot = sender.snapshot()
        receipt = receiver.restore(snapshot)
        moved = (
            snapshot["physical"]["gripper_contacts"] > 0
            and receipt["verified"]
            and digest(receiver.snapshot()) == digest(snapshot)
            and digest(receiver.observe()) == digest(contact)
            and digest(receiver.step(suffix)) == digest(sender.step(suffix))
            and digest(receiver.snapshot()) == digest(sender.snapshot())
        )
    report = dict(
        paired=len(results),
        exact=sum(r["exact"] for r in results),
        devices=len(set(args.gpus)),
        migrated=moved,
        rpc=rpc,
        results=results,
    )
    store_json(args.output / "report.json", report)
    print("Matched", report["exact"], "of", len(results), "migrated", moved)
    if not moved or report["exact"] != len(results):
        raise SystemExit("A transport changed the trajectory")


if __name__ == "__main__":
    main()
