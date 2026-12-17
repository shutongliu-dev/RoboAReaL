"""Independent camera scheduling, replay identity and failure boundaries."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from recipes.libero.env_adapter import LiberoAdapter
from recipes.libero.execution import Execution
from recipes.libero.rendering import RenderPool
from roboareal.resource_plane import ResourceGateway
from roboareal.states import digest


class RenderTests(unittest.TestCase):
    def test_decision_render_validation_and_owner_copy(self):
        w = object.__new__(LiberoAdapter)
        w.execution, w._images = Execution(cache_render=True), None
        w.contract = {"scene": 1}
        w.snapshot = lambda: {"contract": w.contract, "physical": 3}
        obs = dict(step=3)
        results = []

        def render(state, key):
            self.assertEqual(key, digest(w.contract))
            results.append(state)
            return dict(digest=digest(state), observation=dict(obs, images={"cam": "frame"}))

        w.renderer = render
        self.assertEqual(w._complete(obs, "state"), obs)
        self.assertFalse(results)
        w._complete(obs, "full")["images"]["cam"] = None
        self.assertEqual(w._complete(obs, "full")["images"]["cam"], "frame")
        self.assertEqual(len(results), 1)
        w._images = None
        with self.assertRaisesRegex(ValueError, "different"):
            w._complete({"step": 4}, "full")
        w.contract["cameras"] = ["cam", "wrist"]
        with self.assertRaisesRegex(ValueError, "different"):
            w._complete(obs, "full")

    def test_service_transport_retry_singleflight_and_digest_rejection(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        owner = ResourceGateway(tmp)
        self.addCleanup(owner.close)
        owner.attach_scheduler(dict(render=1))
        calls, closed = [], []
        states = [{"i": i} for i in range(2)]
        entered, proceed = threading.Event(), threading.Event()

        class Renderer:
            def __init__(self, **kwargs):
                self.id = len(calls)

            def render_batch(self, batch):
                calls.append(batch)
                if self.id == 0:
                    raise EOFError()
                entered.set()
                if not proceed.wait(5):
                    raise TimeoutError()
                return [dict(digest=digest(s) if not s["i"] else "wrong", observation={}) for s in batch]

            def close(self):
                closed.append(self.id)

        with patch("recipes.libero.rendering.LiberoAdapter", Renderer):
            pool = RenderPool(
                owner,
                {"cache_bytes": 4096},
                python="",
                task="",
                size=64,
                execution=Execution(),
                output=tmp,
                devices=[0],
                metrics=None,
            )
            with ThreadPoolExecutor(2) as workers:
                a = workers.submit(pool, states[0], key="a")
                self.assertTrue(entered.wait(5))
                b = workers.submit(pool, states[0], key="a")
                proceed.set()
                self.assertEqual(a.result(), b.result())
            self.assertEqual(len(calls), 2)
            self.assertEqual(closed, [0])
            with self.assertRaisesRegex(ValueError, "mixed up"):
                pool(states[1], key="a")
            self.assertEqual(len(calls), 3)
            self.assertEqual(closed, [0, 1])

    def test_camera_outage_is_not_an_ambiguous_physics_step(self):
        w = object.__new__(LiberoAdapter)
        w.execution, w._images = Execution(), None
        w.contract = {"scene": 1}
        w.snapshot = lambda: {"physical": 2}

        def offline(state, key):
            raise ConnectionError("renderer disconnected")

        w.renderer = offline
        with self.assertRaisesRegex(RuntimeError, "Camera service"):
            w._complete({"step": 3}, "full")


if __name__ == "__main__":
    unittest.main()
