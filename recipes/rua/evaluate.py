"""Read-only evaluation of an immutable prefix of a native training journal."""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.publication import active_binding, adapter_digest, restore_served_binding, store_json
from roboareal.inference.launch import serve_policy
from .learning import DecisionGroups, held_states
from .runtime import Arena
from .scaling import sweep


async def evaluate(cli):
    journal = RunJournal(cli.run)
    run = read_json(cli.run / "run.json")
    first = run["initial"]
    history = journal.history(first, active_binding(journal.registry))
    requested = sorted(set(cli.steps if cli.steps else [0, len(history)]))
    if not requested or min(requested) < 0 or max(requested) > len(history):
        raise ValueError("Requested step is outside the committed prefix")
    args = SimpleNamespace(
        **run["configuration"],
        policy_gpu=cli.policy_gpu,
        render_gpus=cli.render_gpus,
        port=cli.port,
        memory_fraction=cli.memory_fraction,
    )
    if args.environment != "recipes.rua.learning:DecisionGroups":
        raise ValueError("Expected a ManiSkill decision-group journal")
    args.output = cli.output
    options = args.backend_options or {}
    args.backend_options = options
    if cli.seeds:
        if set(cli.seeds).intersection(options.get("train_seeds", [17, 18])):
            raise ValueError("Evaluation and training seeds overlap")
        options["held_seeds"] = cli.seeds
    cli.output.mkdir(parents=True)
    traces = cli.output / "traces"
    traces.mkdir()
    factory = DecisionGroups(args, {}, traces)
    if adapter_digest(Path(first["adapter"])) != first["weight_sha256"]:
        raise ValueError("Initial adapter digest changed")
    results = []
    with serve_policy(args, cli.output, traces, journal.registry, first):
        async with Arena(cli.output, args) as arena:
            if args.pose:
                await arena.connect_pi05(**options["pi05"])
            await arena.build(factory.held)
            held = held_states(arena.indices, factory.held)
            for step in requested:
                binding = history[step - 1]["publication"]["active"] if step else first
                if step:
                    restore_served_binding(f"http://127.0.0.1:{args.port}", binding)
                policy = factory.policy(binding, evaluation=True)
                rows = await asyncio.gather(
                    *(arena.branch(case, f"eval-{step}-{i}", 80 + i, policy) for i, case in enumerate(held))
                )
                await arena.graph.drain()
                result = dict(
                    step=step,
                    digest=binding["weight_sha256"],
                    hits=sum(r["task_success"] for r in rows),
                    n=len(rows),
                    by_stage={
                        stage: sum(r["task_success"] for r in rows if r["case"].endswith("/" + stage))
                        for stage in ("contact_ready", "hover")
                    },
                )
                print(result, flush=True)
                results.append(result)
                store_json(cli.output / f"held-{step}.json", rows)
                store_json(cli.output / "evaluation.json", results)
            if cli.scale:
                await sweep(arena, policy, list(dict.fromkeys(held[:4] + held[-4:])), "sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--policy-gpu", type=int, required=True)
    parser.add_argument("--render-gpus", type=int, nargs="+", required=True)
    parser.add_argument("--port", type=int, default=29991)
    parser.add_argument("--memory-fraction", type=float, default=0.34)
    parser.add_argument("--scale", action="store_true")
    asyncio.run(evaluate(parser.parse_args()))
