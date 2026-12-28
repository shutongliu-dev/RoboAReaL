"""Identify and reserve explicitly selected GPUs without opening CUDA.

Everything here reads ``nvidia-smi`` or takes an advisory lock. Nothing waits for
a device, and no process is ever signalled.
"""

import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# Shared by every user of the host. A container has its own, so memory in use is
# checked as well.
LOCKS = Path("/tmp")
# An idle data-center GPU reports up to a few hundred MiB.
IDLE_MIB = 1024


class DeviceError(RuntimeError):
    """The selected GPUs cannot be identified or are not free."""


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    driver: str
    used_mib: int
    pids: tuple[int, ...]

    def identity(self):
        return dict(index=self.index, uuid=self.uuid, name=self.name, driver=self.driver)


def select(indices, mask):
    """Accept distinct indices within the devices a resource manager granted."""
    if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
        raise DeviceError("Select distinct nonnegative GPU indices")
    if mask is not None:
        granted = [item.strip() for item in mask.split(",")]
        if not all(item.isdecimal() for item in granted):
            raise DeviceError(
                "CUDA_VISIBLE_DEVICES must list numeric indices to check the selection against it"
            )
        if outside := set(indices) - set(map(int, granted)):
            raise DeviceError(f"GPUs {sorted(outside)} are outside CUDA_VISIBLE_DEVICES={mask}")
    return list(indices)


def _query(kind, fields):
    command = ["nvidia-smi", f"--query-{kind}={','.join(fields)}", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DeviceError(f"Cannot query nvidia-smi: {type(error).__name__}") from error
    if result.returncode:
        raise DeviceError(
            f"nvidia-smi failed with status {result.returncode}: {result.stdout or result.stderr}".strip()
        )
    rows = [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines() if line.strip()]
    if any(len(row) != len(fields) for row in rows):
        raise DeviceError(f"Unexpected nvidia-smi output for {kind}")
    return rows


def inspect(indices):
    """Return the selected GPUs in order, using nvidia-smi's PCI bus numbering."""
    try:
        users = {}
        for uuid, pid in _query("compute-apps", ("gpu_uuid", "pid")):
            users.setdefault(uuid, set()).add(int(pid))
        found = {}
        for index, uuid, name, driver, used in _query(
            "gpu", ("index", "uuid", "name", "driver_version", "memory.used")
        ):
            if int(index) in indices:  # Another GPU may not support a field.
                found[int(index)] = Gpu(
                    int(index), uuid, name, driver, int(used), tuple(sorted(users.get(uuid, ())))
                )
    except ValueError as error:
        raise DeviceError("nvidia-smi does not report process and memory use for these GPUs") from error
    if missing := set(indices) - found.keys():
        raise DeviceError(f"nvidia-smi does not list GPUs {sorted(missing)}")
    return [found[index] for index in indices]


def busy(gpus):
    """Explain why these GPUs are not free, or return an empty list."""
    problems = []
    for gpu in gpus:
        if gpu.pids:
            problems.append(f"GPU {gpu.index} is in use by PIDs {', '.join(map(str, gpu.pids))}")
        elif gpu.used_mib > IDLE_MIB:
            problems.append(
                f"GPU {gpu.index} has {gpu.used_mib} MiB in use by a process this host cannot list"
            )
    return problems


def _open_lock(path):
    # A read-only descriptor can lock a file that another user created. Creating
    # in place of opening would fail for it in a sticky directory.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    try:
        return os.open(path, flags)
    except FileNotFoundError:
        pass
    try:
        fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return os.open(path, flags)
    os.fchmod(fd, 0o644)
    return fd


@contextmanager
def reserve(gpus):
    """Hold one host lock per GPU and yield the descriptors.

    Pass them to each stage. A stage that outlives a killed study then keeps its
    GPUs reserved until it exits.
    """
    import fcntl

    held = []
    try:
        for gpu in sorted(gpus, key=lambda gpu: gpu.uuid):
            try:
                held.append(_open_lock(LOCKS / f"roboareal-{gpu.uuid}.lock"))
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise DeviceError(
                    f"GPU {gpu.index} is reserved by another study, or by a stage "
                    "that is still running after its study stopped"
                ) from error
            except OSError as error:
                raise DeviceError(f"Cannot lock GPU {gpu.index} in {LOCKS}: {error.strerror}") from error
        yield tuple(held)
    finally:
        # Closing without unlocking keeps a surviving stage's share of the lock.
        for fd in held:
            os.close(fd)
