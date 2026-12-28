"""Compare complete contact trajectories after losing a simulator's step reply."""

import argparse
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from roboareal.backends.continuation import Recovery, SimulatorContinuation
from roboareal.backends.publication import store_json
from roboareal.metrics import percentiles
from roboareal.states import digest

from .demonstrations import read_demo
from .env_adapter import LiberoAdapter
from .worker import SPATIAL


class LossyWorker(LiberoAdapter):
    """Fault only after the real simulator completed this action."""

    drop = False

    def step(self, action):
        result = super().step(action)
        if self.drop:
            self.drop = False
            self.close()
            raise EOFError("injected lost simulator response")
        return result


def execute(worker, demo, data, *, inject=False):
    start, prefix, suffix = data
    obs = [worker.reset(demo, {"initial": start})]
    for controls in (prefix[: len(prefix) // 2], prefix[len(prefix) // 2 :]):
        obs.append(worker.step(controls))
    contact = worker.snapshot()["physical"]["gripper_contacts"]
    if contact < 1:
        raise ValueError("Expected actual gripper contact")
    if inject:
        worker.worker.drop = True
    for i in range(0, len(suffix), 10):
        obs.append(worker.step(suffix[i : i + 10]))
        if obs[-1]["terminated"]:
            break
    return dict(
        observations=digest(obs),
        final=digest(worker.snapshot()),
        frames=len(obs),
        contacts=contact,
        success=obs[-1]["success"],
        steps=obs[-1]["step"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--demos", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    task = SPATIAL[0]

    def launch(generation):
        return LossyWorker(
            python=args.python,
            task=task,
            gpu=args.gpus[generation % len(args.gpus)],
            log_path=args.output / f"sim-{generation}.log",
        )

    with ExitStack() as stack:
        reference = launch(0)
        stack.callback(reference.close)
        slots = {n: SimulatorContinuation(launch, Recovery(interval=n)) for n in (1, 3)}
        for slot in slots.values():
            stack.callback(slot.close)
        for i, demo in enumerate(args.demos):
            data = read_demo(args.data, task, demo)
            expected = execute(reference, demo, data)
            for interval in (1, 3) if i % 2 == 0 else (3, 1):
                slot = slots[interval]
                events = []
                with slot.events(events.append):
                    start = time.perf_counter_ns()
                    actual = execute(slot, demo, data, inject=True)
                    elapsed = time.perf_counter_ns() - start
                (repair,) = [e for e in events if e["kind"] == "recovered"]
                if repair["replayed"] != 2 % interval:
                    raise AssertionError("Unexpected number of reissued action chunks")
                results.append(
                    dict(
                        demo=demo,
                        interval=interval,
                        elapsed_s=elapsed / 1e9,
                        recovery_s=repair["elapsed_ns"] / 1e9,
                        replayed=repair["replayed"],
                        checkpoint_s=sum(e["elapsed_ns"] for e in events if e["kind"] == "checkpoint") / 1e9,
                        exact=expected == actual,
                        **actual,
                    )
                )
    summary = {
        str(n): dict(
            recovery_s=percentiles(r["recovery_s"] for r in results if r["interval"] == n),
            checkpoint_s=percentiles(r["checkpoint_s"] for r in results if r["interval"] == n),
        )
        for n in slots
    }
    report = dict(
        distinct_devices=len(set(args.gpus)),
        trials=len(results),
        exact=sum(r["exact"] for r in results),
        summary=summary,
        results=results,
    )
    store_json(args.output / "report.json", report)
    print({k: v for k, v in report.items() if k != "results"})
    if report["trials"] != report["exact"]:
        raise SystemExit("A replay changed a trajectory")


if __name__ == "__main__":
    main()
