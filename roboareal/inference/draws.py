"""Optional common random numbers for paired vLLM evaluation panels.

The schedule depends on the complete task and request admission order, never
on the worker, model alias, training seed, panel order or evaluation shard.
"""

import hashlib
import json
from pathlib import Path
import re

SCHEME = "task-draw-v1"


def _digest(data):
    data = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def schedule(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Use a nonnegative signed 64-bit sampling seed")
    return {"scheme": SCHEME, "seed": seed}


def case_key(plan, task):
    if plan != schedule(plan.get("seed")):
        raise ValueError("Unsupported evaluation sampling plan")
    return _digest([plan, task])


def draw_seed(key, index):
    if not re.fullmatch("[0-9a-f]{64}", key) or type(index) is not int or index < 0:
        raise ValueError("Invalid evaluation draw")
    return int(_digest([key, index])[:16], 16) % (2**63)


def prepare(directory, key):
    draw_seed(key, 0)
    (directory / "draws").mkdir()
    (directory / "draw-key").write_text(key, encoding="ascii")


def reserve(directory, request):
    """Reserve a distinct ordinal across concurrent API workers in one session."""
    if getattr(request, "seed", None) is not None:
        raise ValueError("Cannot replace an explicit agent sampling seed")
    key = (directory / "draw-key").read_text(encoding="ascii")
    folder = directory / "draws"
    index = sum(1 for _ in folder.iterdir())
    while True:
        seed = draw_seed(key, index)
        try:
            (folder / str(index)).touch(exist_ok=False)
        except FileExistsError:
            index += 1
            continue
        request.seed = seed
        return {"draw": index, "sampling_seed": seed}


def _prompt_hash(trace):
    layout = trace["vision_layout"].get("image", [])
    refs = trace.get("vision_refs")
    if "vision_ref" in trace:
        refs = [trace["vision_ref"]]
    if len(layout) != len(refs or []):
        return None  # Inline pixels cannot be identified by placeholder tokens.
    return _digest([trace["prompt_ids"], layout, refs or []])


def record_context_rejection(directory, trace):
    """Record a render-time rejection separately. Never recycle its ordinal."""
    from roboareal.backends.publication import store_json

    fields = {k: trace[k] for k in ("draw", "sampling_seed", "captured_at_ns", "session_digest")}
    store_json(
        directory / f"rejected-{trace['draw']}.json", dict(fields, reason="input_tokens"), immutable=True
    )


def _check_rejections(receipt, key):
    tail = receipt.get("rejected_after_terminal", [])
    if not isinstance(tail, list):
        raise ValueError("Invalid rejection receipts")
    for i, row in enumerate(tail, len(receipt["draws"])):
        if (
            row.get("reason") != "input_tokens"
            or row.get("draw") != i
            or row.get("sampling_seed") != draw_seed(key, i)
            or type(row.get("captured_at_ns")) is not int
            or type(receipt.get("terminal_ns")) is not int
            or not 0 < receipt["terminal_ns"] <= row["captured_at_ns"]
        ):
            raise ValueError("Invalid post-terminal rejection receipt")


def audit(calls, key, directory, *, terminal_ns=None):
    """Require every completion, plus evidence for any rejected post-terminal suffix."""
    directory = Path(directory)
    calls = sorted(calls, key=lambda pair: pair[1]["draw"])
    rejected = list(directory.glob("rejected-*.json"))
    total = len(calls) + len(rejected)
    if not calls or {p.name for p in (directory / "draws").iterdir()} != {str(i) for i in range(total)}:
        raise ValueError("Incomplete evaluation draw receipts")
    rows = []
    for index, (_, trace) in enumerate(calls):
        seed = draw_seed(key, index)
        if (trace["draw"], trace["sampling_seed"]) != (index, seed):
            raise ValueError("Duplicate or mismatched evaluation draw")
        rows.append({"seed": seed, "prompt": _prompt_hash(trace), "reply": _digest(trace["response_ids"])})
    receipt = {"case_key": key, "draws": rows}
    if rejected:
        tail = []
        for path in rejected:
            record = json.loads(path.read_bytes())
            if (
                record.pop("session_digest") != directory.name
                or path.name != f"rejected-{record['draw']}.json"
            ):
                raise ValueError("Mismatched rejection receipt")
            tail.append(record)
        receipt.update(rejected_after_terminal=sorted(tail, key=lambda r: r["draw"]), terminal_ns=terminal_ns)
        _check_rejections(receipt, key)
    return receipt


def validate(receipt, plan, task):
    if plan is None:
        if receipt is not None:
            raise ValueError("Unexpected evaluation draw receipts")
        return
    key = case_key(plan, task)
    if not receipt or receipt.get("case_key") != key or not receipt.get("draws"):
        raise ValueError("Different evaluation schedule or task")
    _check_rejections(receipt, key)
    for i, draw in enumerate(receipt["draws"]):
        if (
            draw.get("seed") != draw_seed(key, i)
            or not re.fullmatch("[0-9a-f]{64}", draw.get("reply") or "")
            or (draw.get("prompt") is not None and not re.fullmatch("[0-9a-f]{64}", draw["prompt"]))
        ):
            raise ValueError("Invalid evaluation draw receipt")
