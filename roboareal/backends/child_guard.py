"""Tie an owned Linux process group to the lifetime of its launcher."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def guarded_command(command):
    """Return an argv for subprocesses launched with start_new_session=True."""
    if sys.platform.startswith("linux"):
        return [sys.executable, __file__, str(os.getpid()), *command]
    return command


def _reap():
    """Collect adopted grandchildren, including detached inference workers."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if not pid:
            return False


def _child_pids():
    # Some container kernels omit CONFIG_PROC_CHILDREN. Ask the kernel which
    # visible PIDs are *our* children without consuming their exit status.
    current = Path(f"/proc/self/task/{os.getpid()}/children")
    try:
        return [int(child) for child in current.read_text().split()]
    except FileNotFoundError:
        children = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            try:
                result = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except (ChildProcessError, ProcessLookupError):
                continue
            if result is None:
                children.append(pid)
        return children


def _signal_children(sig):
    # The guard is single-threaded and is the only waiter. A child PID
    # cannot be reused until this process reaps it. Never signal a saved PID.
    for child in _child_pids():
        try:
            os.kill(child, sig)
        except ProcessLookupError:
            pass


def _finish(process):
    """A server may exit first while leaving an engine on a GPU."""
    if process.poll() is not None and _reap():
        return
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpgrp(), signal.SIGTERM)
    deadline = time.monotonic() + 5
    while True:
        # poll first so Popen sees its own child's status before waitpid(-1).
        if process.poll() is not None and _reap():
            return
        now = time.monotonic()
        _signal_children(signal.SIGTERM if now < deadline else signal.SIGKILL)
        if now >= deadline + 3:
            raise TimeoutError("Owned children did not exit")
        time.sleep(0.05)


def main():
    parent = int(sys.argv[1])
    if os.getpgrp() != os.getpid():
        raise RuntimeError("Child guard requires its own process group")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0):  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "Could not register parent death signal")
    if libc.prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "Could not adopt orphaned service workers")
    if stopping or os.getppid() != parent:
        return 1
    guard_pid = os.getpid()

    def tie_child_to_guard():
        # This entry point owns exactly one thread. If a job manager kills
        # the guard itself, the direct child (including nvidia-smi) must stop.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != guard_pid:
            os._exit(125)

    process = subprocess.Popen(sys.argv[2:], preexec_fn=tie_child_to_guard)
    try:
        while not stopping:
            status = process.poll()
            if status is not None:
                return status
            time.sleep(0.1)
        return 128 + signal.SIGTERM
    finally:
        _finish(process)


if __name__ == "__main__":
    sys.exit(main())
