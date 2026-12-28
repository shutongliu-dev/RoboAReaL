"""Publish one verified external LoRA update on a local, single-replica service."""

import argparse
import json
from pathlib import Path

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import (
    active_binding,
    binding_path,
    make_binding,
    restore_served_binding,
    store_json,
    sync_checkpoint,
)


def publish(root, output, url):
    report = json.loads((output / "result.json").read_text())
    (step,) = report["updates"]
    journal = RunJournal(root)
    with journal.lock():
        previous = active_binding(journal.registry)
        ranks = step["ranks"]
        if (
            report["weight_kind"] != "lora"
            or previous != report["initial"]
            or step["policy"] != previous["weight_sha256"]
            or step["revision"] != previous["revision"] + 1
            or not step["tokens"]
            or step["context_loss"]
            or step["lag"]
            or len(ranks) != report["world"]
            or len({r["digest"] for r in ranks}) != 1
            or ranks[0]["digest"] == previous["weight_sha256"]
        ):
            raise ValueError("Missing or stale update")
        path = output / "adapter"
        sync_checkpoint(path)
        alias = f"roboareal-v{step['revision']}"
        entry = make_binding(alias, step["revision"], ranks[0]["digest"], path)
        restore_served_binding(url, entry)
        store_json(binding_path(journal.registry, alias), entry, immutable=True)
        cfg = json.loads((root / "run.json").read_text())
        cfg["initial"] = entry
        store_json(output / "run.json", cfg, immutable=True)
        store_json(journal.registry / "active.json", {"alias": alias})
        return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    print(publish(args.root, args.output, args.url)["alias"])
