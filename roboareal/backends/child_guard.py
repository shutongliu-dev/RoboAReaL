"""Tie an owned Linux process group to the lifetime of its launcher."""

import ctypes
import os
import signal
import subprocess
import sys
import time


def guarded_command(command):
    """Return an argv for subprocesses launched with start_new_session=True."""
    if sys.platform.startswith("linux"):
        return [sys.executable, __file__, str(os.getpid()), *command]
    return command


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
    if os.getppid() != parent:
        return 1
    process = subprocess.Popen(sys.argv[2:])
    while not stopping:
        status = process.poll()
        if status is not None:
            return status
        time.sleep(0.1)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(os.getpgrp(), signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    os.killpg(os.getpgrp(), signal.SIGKILL)


if __name__ == "__main__":
    sys.exit(main())
