"""Fixed-panel evaluation of archived policies with the original external agent."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from roboareal.backends.journal import RunJournal, read_json
from roboareal.backends.retention import archive_access, retirement
from roboareal.backends.publication import (
    active_binding,
    binding_path,
    native_rollout,
    restore_served_binding,
    store_json,
    verify_weight,
    weight_kind,
    weight_path,
)
from roboareal.inference.launch import engine_config, serve_policy
from roboareal.inference.draws import schedule, validate as validate_draws
from roboareal.inference.router import ReplicaPool
from .external import ExternalRollouts
from .ledger import launches
from .policies import NATIVE_PANEL, evaluation_run, is_native


def case_record(task, binding, row):
    if row["policy_version"] != binding["weight_sha256"][:16] or json.loads(row["case"]) != task:
        raise ValueError("Episode belongs to a different evaluation case or checkpoint")
    success = row["metrics"].get("success")
    if success is not None and type(success) is not bool:
        raise ValueError("Expose simulator success as a boolean or omit it")
    return dict(
        task=task,
        digest=binding["weight_sha256"],
        agent=row["agent"],
        **({"sampling": row["metrics"]["sampling"]} if "sampling" in row["metrics"] else {}),
        reward=row["reward"],
        success=success,
        truncated=row["metrics"].get("truncated"),
        calls=len(row["turns"]),
        images=sum(row["image_counts"]),
        tools=row["tool_calls"],
        seconds=row["wall_seconds"],
        episode=row["identity"],
    )


def summarize(rows):
    def stats(items):
        defined = [r["success"] for r in items if r["success"] is not None]
        return dict(
            n=len(items),
            hits=sum(defined) if len(defined) == len(items) else None,
            mean_reward=sum(r["reward"] for r in items) / len(items),
            truncated=sum(bool(r["truncated"]) for r in items),
            calls=sum(r["calls"] for r in items),
            images=sum(r["images"] for r in items),
            tools=dict(Counter(t for r in items for t in r["tools"])),
        )

    if not rows or len({r["digest"] for r in rows}) != 1:
        raise ValueError("A panel requires results from one policy")
    agents = sorted({r["agent"] for r in rows})
    return dict(**stats(rows), agents={a: stats([r for r in rows if r["agent"] == a]) for a in agents})


def panel(backend, binding, tasks, directory, workers, *, sampling=None):
    """Resume complete cases verbatim. Never filter by score or resample a task on failure."""
    directory.mkdir(exist_ok=True)
    cases = [directory / f"case-{i:05}.json" for i in range(len(tasks))]
    todo = [i for i, f in enumerate(cases) if not f.exists()]
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            pending = {pool.submit(backend.sample_task, tasks[i], binding, directory): i for i in todo}
            for future in as_completed(pending):
                i = pending[future]
                try:
                    row = future.result()
                    record = case_record(tasks[i], binding, row)
                    validate_draws(record.get("sampling"), sampling, tasks[i])
                except Exception as error:
                    failed.append((i, error))
                    store_json(
                        directory / f"attempt-failed-{i:05}.json", {"index": i, "error": type(error).__name__}
                    )
                    continue
                store_json(cases[i], record, immutable=True)
                print(binding["alias"], i, record["agent"], record["success"], flush=True)
        except BaseException:
            # Leaving the pool waits for its queue. Without this, an interrupt
            # samples every remaining case and stores none of them.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    if failed:
        raise RuntimeError(f"Incomplete evaluation cases {[i for i, _ in failed]}") from failed[0][1]
    rows = [read_json(path) for path in cases]
    if any(
        r["task"] != task or r["digest"] != binding["weight_sha256"]
        for task, r in zip(tasks, rows, strict=True)
    ) or len({r["episode"] for r in rows}) != len(rows):
        raise ValueError("A duplicate or unexpected episode was found")
    for row in rows:
        validate_draws(row.get("sampling"), sampling, row["task"])
    return dict(**summarize(rows), recovered_cases=len(list(directory.glob("attempt-failed-*.json"))))


def serving_fraction(root, override):
    """Deployment settings aren't part of an immutable training signature."""
    if override is not None:
        return override
    last = max(root.glob("startup-*.json"), default=None)
    return read_json(last).get("memory_fraction", 0.38) if last is not None else 0.38


@contextmanager
def panel_registry(directory, bindings):
    """Pin a recorder to its own resident weights, independent of live publication."""
    first = bindings[0]
    kind = weight_kind(first)
    if any(weight_kind(b) != kind for b in bindings) or (kind == "full" and len(bindings) != 1):
        raise ValueError("One full checkpoint or a set of LoRAs per evaluation process")
    with TemporaryDirectory(dir=directory, prefix="bindings-") as tmp:
        registry = Path(tmp)
        for entry in bindings:
            store_json(binding_path(registry, entry["alias"]), entry, immutable=True)
        store_json(registry / "active.json", {"alias": first["alias"]}, immutable=True)
        yield registry


def committed_policies(root):
    """Configuration, bindings in step order, and a retirement check for either trainer."""
    if is_native(root):
        configuration, bindings = evaluation_run(root)
        return configuration, bindings, lambda step: None
    journal = RunJournal(root)
    run = read_json(root / "run.json")
    history = journal.history(run["initial"], active_binding(journal.registry))
    bindings = [run["initial"], *(row["publication"]["active"] for row in history)]
    return (
        run["configuration"],
        bindings,
        lambda step: retirement(journal, history[step - 1]) if step else None,
    )


def evaluate(cli):
    if cli.resume and not (cli.output / "evaluation-plan.json").is_file():
        raise ValueError("--resume requires an existing evaluation directory with evaluation-plan.json")
    source = cli.run.resolve(strict=True)
    configuration, policies, retired = committed_policies(source)
    first = policies[0]
    steps = sorted(set(cli.steps or [0, len(policies) - 1]))
    if min(steps) < 0 or max(steps) >= len(policies):
        raise ValueError("Requested a step outside the committed training prefix")
    bindings = [policies[s] for s in steps]
    args = SimpleNamespace(
        **configuration,
        policy_gpu=cli.policy_gpu,
        render_gpus=cli.render_gpus,
        port=cli.port,
        memory_fraction=serving_fraction(source, cli.memory_fraction),
    )
    opts = args.backend_options
    provider = opts.get("provider", "vllm")
    proxy = provider == "areal-sglang"
    full = weight_kind(first) == "full"
    args.evaluation_workspace = getattr(cli, "agent_workspace", None)
    if args.evaluation_workspace is not None:
        args.evaluation_workspace = args.evaluation_workspace.resolve()
    args.evaluation_sampling = None
    if getattr(cli, "sampling_seed", None) is not None:
        if provider != "vllm":
            raise ValueError("Per-request paired sampling currently requires vLLM")
        args.evaluation_sampling = schedule(cli.sampling_seed)
    if (
        args.environment != "roboareal.rollout.external:ExternalRollouts"
        or provider not in {"vllm", "areal-sglang"}
        or (proxy and full)
    ):
        raise ValueError("Expected an external agent with vLLM or an AReaL SGLang LoRA proxy")
    if len(cli.render_gpus) != len(set(cli.render_gpus)):
        raise ValueError("Provide distinct render GPUs")
    if not (
        0 < cli.port <= 65535 and 0 < args.memory_fraction < 1 and min(cli.policy_gpu, *cli.render_gpus) >= 0
    ):
        raise ValueError("Invalid server or GPU settings")
    args.router = ReplicaPool([args.port])
    args.output = cli.output.resolve()
    args.processor_cache = opts.get("processor_cache_gb", 0)
    args.max_sequences = opts.get("max_sequences", 0)
    args.output.mkdir(parents=True, exist_ok=cli.resume)
    traces = args.output / "traces"
    traces.mkdir(exist_ok=True)
    with ExitStack() as stack:
        stack.enter_context(archive_access(source))
        for step in steps:
            if retired(step) is not None:
                raise ValueError(f"Evaluation step {step} has been retired")
        stack.enter_context(RunJournal(args.output).lock())
        backend = ExternalRollouts(args, args.deployment, traces)
        stack.callback(backend.close)
        tasks = list(backend.adapter.evaluation_tasks(cli.seeds))
        if not tasks or len(set(json.dumps(t, sort_keys=True, allow_nan=False) for t in tasks)) != len(tasks):
            raise ValueError("Provide a nonempty list of distinct evaluation tasks")
        plan = dict(
            source=str(source), steps=steps, digests=[b["weight_sha256"] for b in bindings], tasks=tasks
        )
        if native_launches := launches(source):
            # Stable across recovery and moving the archive to an evaluation host.
            plan["initial_launch"] = native_launches[0]
            plan["native_panel"] = NATIVE_PANEL
        if args.evaluation_workspace is not None:
            plan["agent_workspace"] = str(args.evaluation_workspace)
        if args.evaluation_sampling is not None:
            plan["sampling"] = args.evaluation_sampling
        receipt = args.output / "evaluation-plan.json"
        results = []
        if receipt.exists():
            if read_json(receipt) != plan:
                raise ValueError("Resume requires the original evaluation panel")
            from .panel_audit import resume_prefix

            results = resume_prefix(args.output)
            # Keep the archive integrity checks even when a complete prefix
            # can be reused without starting any policy or simulator workers.
            for binding in bindings[: len(results)]:
                if weight_kind(binding) != weight_kind(first):
                    raise ValueError("Weight representation changed during evaluation")
                if full:
                    from roboareal.weights import full_model_digest

                    if full_model_digest(weight_path(binding)) != binding["weight_sha256"]:
                        raise ValueError("Archived checkpoint digest changed")
                else:
                    verify_weight(binding)
            steps, bindings = steps[len(results) :], bindings[len(results) :]
            if not steps:
                summary = args.output / "evaluation.json"
                if not summary.exists() or read_json(summary) != results:
                    store_json(summary, results)
                return results
        else:
            store_json(receipt, plan, immutable=True)
        start = bindings[0]
        engine = None
        endpoint = f"http://127.0.0.1:{args.port}"
        if not full:
            verify_weight(start)
            registry = stack.enter_context(panel_registry(args.output, bindings))
            stack.enter_context(serve_policy(args, args.output, traces, registry, start))
            if proxy:
                from transformers import AutoConfig

                config = engine_config(
                    args, full=False, experiment="roboareal", trial="evaluation", concurrency=backend.workers
                )
                engine = stack.enter_context(native_rollout(endpoint, args.output, config))
                model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
                backend.connect_engine(engine, stack, model_config.image_token_id)
        for step, binding in zip(steps, bindings, strict=True):
            with ExitStack() as services:
                if weight_kind(binding) != weight_kind(first):
                    raise ValueError("Weight representation changed during evaluation")
                if full:
                    from roboareal.weights import full_model_digest

                    if full_model_digest(weight_path(binding)) != binding["weight_sha256"]:
                        raise ValueError("Archived checkpoint digest changed")
                    # Only this version is resident. A separate process also
                    # prevents KV or encoder state from crossing full policies.
                    logs = args.output / f"server-{step}"
                    logs.mkdir(exist_ok=True)
                    args.steps = 0
                    registry = services.enter_context(panel_registry(logs, [binding]))
                    services.enter_context(serve_policy(args, logs, traces, registry, binding))
                elif binding != start:
                    restore_served_binding(endpoint, binding, sglang=proxy)
                if engine is not None:
                    engine.set_version(binding["revision"])
                args.router.admit(args.port, binding["alias"], binding["weight_sha256"])
                stats = panel(
                    backend,
                    binding,
                    tasks,
                    args.output / f"step-{step}",
                    backend.workers,
                    sampling=args.evaluation_sampling,
                )
                args.router.retire(binding["alias"], binding["weight_sha256"])
                results.append(dict(step=step, digest=binding["weight_sha256"], **stats))
                print(results[-1], flush=True)
                store_json(args.output / "evaluation.json", results)
        return results
