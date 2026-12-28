"""Self-contained offline timeline viewer for a Perfetto-compatible report."""

from importlib.resources import files
import json


def render(trace):
    from .timeline import coverage

    data = dict(trace)
    if "otherData" not in data:
        data["otherData"] = coverage(data["traceEvents"])
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return (
        files("roboareal").joinpath("viewer.html").read_text(encoding="utf-8").replace("__TRACE__", payload)
    )
