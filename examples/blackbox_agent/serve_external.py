"""Start a private vLLM instance with external tool-call capture for a LoRA experiment."""

import argparse
import json
from pathlib import Path
import signal
import threading

from roboareal.backends.journal import RunJournal
from roboareal.backends.publication import weight_kind, verify_weight
from roboareal.inference.launch import serve_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--policy-gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=29731)
    parser.add_argument("--memory-fraction", type=float, default=0.38)
    args = parser.parse_args()
    cfg = json.loads((args.source_run / "run.json").read_text())
    initial = cfg["initial"]
    if weight_kind(initial) != "lora":
        raise ValueError("This example publishes LoRA adapters only")
    verify_weight(initial)
    args.root.mkdir(parents=True)
    journal = RunJournal(args.root)
    journal.initialize(initial, cfg["configuration"])
    traces = args.root / "traces"
    traces.mkdir()
    args.model = cfg["configuration"]["model"]
    args.startup_timeout = 300
    args.max_model_len = 24576
    args.max_lag = 1
    args.render_gpus = []
    args.external_capture = True
    args.chat_options = [
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with serve_policy(args, args.root, traces, journal.registry, initial):
        print(f"Ready at http://127.0.0.1:{args.port}/v1 with {initial['alias']}", flush=True)
        stop.wait()


if __name__ == "__main__":
    main()
