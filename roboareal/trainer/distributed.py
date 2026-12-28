"""Control plane for one rollout controller and cooperating AReaL FSDP ranks.

All ranks drive the same upstream PPOTrainer. Only the controller admits work
and publishes weights. The control group exchanges decisions and small receipts.
The model, gradients and optimizer use AReaL's own collectives.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
import os
import time


@dataclass(frozen=True)
class ActorGroup:
    rank: int = 0
    world: int = 1
    cpu: object = None

    @property
    def leader(self):
        return self.rank == 0

    def barrier(self):
        if self.world > 1:
            from torch import distributed as dist

            dist.barrier(group=self.cpu)

    def broadcast(self, value=None):
        if self.world == 1:
            return value
        from torch import distributed as dist

        data = [value]
        dist.broadcast_object_list(data, src=0, group=self.cpu)
        return data[0]

    def gather(self, value):
        if self.world == 1:
            return [value]
        from torch import distributed as dist

        data = [None] * self.world
        dist.all_gather_object(data, value, group=self.cpu)
        return data

    def primary(self, fn):
        if self.world == 1:
            return fn()
        value = None
        if self.leader:
            try:
                value = fn()
            except BaseException as error:
                self.broadcast((type(error).__name__, None))
                raise
        failure, result = self.broadcast((None, value))
        if failure:
            raise RuntimeError(f"Controller aborted the current operation ({failure})")
        return result


class RolloutGate:
    """Pause a single shared service at an all-rank publication boundary."""

    def __init__(self, ranks, engine, *, drain=None):
        self.ranks = ranks
        self.engine = engine
        self.drain = drain
        self.timings = {}

    def pause(self):
        def pause():
            if self.drain:
                self.timings = {"quiesce_started_ns": time.time_ns()}
                self.drain.quiesce()
                self.timings["quiesce_finished_ns"] = time.time_ns()
            self.engine.pause()

        self.ranks.primary(pause)

    def resume(self):
        def resume():
            self.engine.resume()
            if self.drain:
                self.drain.reopen()

        self.ranks.primary(resume)


def init_actor_collectives(dist, timeout):
    """Keep old peer addresses out of a restarted process group.

    A torchrun agent may retain its rendezvous store across worker restarts.
    Gloo and NCCL must never read keys published by the previous attempt.
    """
    launch = os.getenv("ROBOAREAL_LAUNCH_ID")
    if not launch:
        dist.init_process_group("nccl", timeout=timeout)
        return
    attempt = int(os.environ["TORCHELASTIC_RESTART_COUNT"])
    store, rank, world = next(dist.rendezvous("env://", timeout=timeout))
    store = dist.PrefixStore(f"roboareal/{launch}/{attempt}/", store)
    store.set_timeout(timeout)
    dist.init_process_group("nccl", timeout=timeout, store=store, rank=rank, world_size=world)


@contextmanager
def actor_group(args):
    import torch
    from torch import distributed as dist

    if os.getenv("ROBOAREAL_DEBUG_STACKS") == "1":
        import faulthandler
        import signal

        faulthandler.register(signal.SIGUSR2, all_threads=True)

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    world = int(os.environ.get("WORLD_SIZE", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if (
        not all(d.isdecimal() for d in devices)
        or len(set(devices)) != len(devices)
        or not 0 <= local_rank < len(devices)
        or world != len(devices)
        or set(map(int, devices)).intersection([args.policy_gpu, *args.replica_gpus])
    ):
        raise ValueError("Expose one device per local torchrun actor and separate GPUs for inference")
    torch.cuda.set_device(local_rank)
    if world == 1:
        yield ActorGroup()
        return
    timeout = timedelta(
        seconds=max(1800, args.startup_timeout * (1 + len(args.replica_gpus)), args.episode_timeout * 4)
    )
    init_actor_collectives(dist, timeout)
    try:
        group = dist.new_group(backend="gloo", timeout=timeout)
        yield ActorGroup(dist.get_rank(), world, group)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
