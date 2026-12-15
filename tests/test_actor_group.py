import importlib.util
from pathlib import Path
import tempfile
import unittest

from roboareal.trainer.distributed import ActorGroup, RolloutGate


def exercise_peer(rank, rendezvous):
    from datetime import timedelta
    from torch import distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=40))
    try:
        ranks = ActorGroup(rank, 2, dist.group.WORLD)
        events = []

        class Engine:
            def pause(self):
                events.append("pause")

            def resume(self):
                events.append("resume")

        gate = RolloutGate(ranks, Engine() if rank == 0 else None)
        gate.pause()
        gate.resume()
        if ranks.gather(events) != [["pause", "resume"], []]:
            raise AssertionError("Service was controlled more than once")

        def fail():
            raise ValueError("failed evaluation")

        try:
            ranks.primary(fail)
        except (ValueError, RuntimeError) as e:
            if type(e) is not (ValueError if rank == 0 else RuntimeError):
                raise
        else:
            raise AssertionError("Rank failed to observe a controller error")
        if ranks.primary(lambda: 42) != 42:
            raise AssertionError("Lost rank order")
    finally:
        dist.destroy_process_group()


class ControllerTests(unittest.TestCase):
    def test_standalone_has_no_distributed_dependency(self):
        group = ActorGroup()
        self.assertTrue(group.leader)
        self.assertEqual(group.primary(lambda: {"id": 12}), {"id": 12})
        self.assertEqual(group.gather("ok"), ["ok"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_two_rank_controller_failure_does_not_leave_waiting_peers(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(exercise_peer, args=((Path(folder) / "rendezvous").as_uri(),), nprocs=2)
