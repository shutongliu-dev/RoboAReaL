import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
import time

from roboareal.capabilities import CapabilityOffer
from roboareal.resource_plane import ResourceGateway
from roboareal.reuse import PrefixCache
from roboareal.rollout.external import Episode
from roboareal.rollout.reset import ResetPlan, ResetPrefetch, prepare_environment


class Counter:
    capabilities = CapabilityOffer(
        2, frozenset({"snapshot", "restore", "rng", "controller_state", "migrate", "pending_ops"})
    )

    def reset(self, seed, options):
        self.value = seed + options["offset"]
        return self.observe()

    def observe(self):
        return {"value": self.value}

    def step(self, n):
        self.value += n
        return self.observe()

    def snapshot(self):
        return dict(value=self.value)

    def restore(self, state):
        self.value = state.pop("value")
        return {"verified": True}

    def close(self):
        pass


class ResetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.plan = ResetPlan("counter:v1", 11, {"offset": 2}, (1, 2, 3))
        self.cache = PrefixCache(1024)

    def open(self, name, env):
        directory = Path(self.tmp.name) / name
        gateway = ResourceGateway(directory)
        self.addCleanup(gateway.close)
        gateway.open_agent_session("owner", session_id=name)
        gateway.environments.register("test", lambda: env)
        sid, _ = gateway.open_environment("test", "owner", parent_agent=name)
        return Episode(directory, name, {}, gateway, sid)

    def prepare(self, ep, plan=None):
        return prepare_environment(ep, plan or self.plan, self.cache, timeout=3)

    def test_fresh_sessions_never_share_mutable_state_or_rewards(self):
        a = self.open("a", Counter())
        b = self.open("b", Counter())
        c = self.open("c", Counter())
        first = self.prepare(a)
        a.step(4)
        a.gateway.reward("a", 1)
        second = self.prepare(b)
        b.step(2)
        third = self.prepare(c)
        self.assertEqual([r["source"] for r in (first, second, third)], ["miss", "hit", "hit"])
        self.assertEqual(first["state"], second["state"])
        self.assertEqual([ep.observe()["value"] for ep in (a, b, c)], [23, 21, 19])
        self.assertEqual(c.gateway.trajectory("c")["rewards"], [])
        self.assertEqual(self.cache.hits, 2)

    def test_downgrade_and_changed_observation(self):
        first = self.open("first", Counter())
        self.prepare(first)
        env = Counter()
        env.capabilities = CapabilityOffer(1)
        self.assertEqual(self.prepare(self.open("second", env))["source"], "unsupported")
        self.assertEqual(env.value, 19)
        other = Counter()
        other.observe = lambda: {"value": 9999}
        with self.assertRaisesRegex(ValueError, "differs"):
            self.prepare(self.open("third", other))
        plan = ResetPlan("counter:v2", 11, {"offset": 2}, (1, 2, 3))
        self.assertEqual(self.prepare(self.open("fourth", Counter()), plan)["source"], "miss")

    def test_failed_producer_does_not_poison_or_block_future_requests(self):
        calls = []
        release, entered = Event(), Event()

        def produce():
            calls.append(True)
            entered.set()
            self.assertTrue(release.wait(3))
            raise ValueError("bad initial state")

        with ThreadPoolExecutor(max_workers=2) as pool:
            owner = pool.submit(self.cache.get_sync, "k", produce)
            self.assertTrue(entered.wait(3))
            with self.assertRaises(TimeoutError):
                self.cache.get_sync("k", produce, timeout=0.01)
            self.assertEqual(self.cache.get_sync("other", lambda: b"rgb"), (b"rgb", "miss"))
            release.set()
            with self.assertRaisesRegex(ValueError, "bad initial"):
                owner.result(3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.cache.get_sync("k", lambda: b"valid"), (b"valid", "miss"))

    def test_sync_and_async_share_the_same_producer(self):
        async def run():
            entered, release = asyncio.Event(), asyncio.Event()

            async def build():
                entered.set()
                await release.wait()
                return b"value"

            owner = asyncio.create_task(self.cache.get("key", build, len))
            await entered.wait()
            waiter = asyncio.create_task(asyncio.to_thread(self.cache.get_sync, "key", lambda: b"bad"))
            async with asyncio.timeout(5):
                while not self.cache.coalesced:
                    await asyncio.sleep(0.001)
            release.set()
            self.assertEqual(await owner, b"value")
            self.assertEqual(await waiter, (b"value", "coalesced"))

        asyncio.run(run())

    def test_preview_coalesces_and_recovers_from_speculation_failure(self):
        for bad in (False, True):
            with self.subTest(failure=bad):
                self.cache = PrefixCache(1024)
                entered, release = Event(), Event()
                closed = []

                class Preview(Counter):
                    def reset(worker, seed, options):
                        entered.set()
                        self.assertTrue(release.wait(4))
                        if bad:
                            raise OSError("worker lost")
                        return super().reset(seed, options)

                    def close(worker):
                        closed.append(True)

                preview = ResetPrefetch(Preview, self.cache)
                self.addCleanup(preview.close)
                ep = self.open(str(bad), Counter())
                self.assertTrue(preview.submit(lambda: self.plan))
                self.assertTrue(entered.wait(4))
                self.assertFalse(preview.submit(lambda: self.plan))
                with ThreadPoolExecutor(1) as foreground:
                    result = foreground.submit(self.prepare, ep)
                    end = time.monotonic() + 2
                    while not self.cache.stats()["coalesced"] and time.monotonic() < end:
                        time.sleep(0.001)
                    release.set()
                    record = result.result(4)
                self.assertEqual(record["source"], "miss" if bad else "coalesced")
                self.assertEqual(record.get("prefetch_failed", False), bad)
                self.assertEqual(ep.observation, {"value": 19})
                profile = preview.close()
                self.assertEqual(profile["busy"], 1)
                self.assertEqual(profile.get("failed", 0), int(bad))
                self.assertEqual(closed, [True])
                self.assertEqual(preview.close(), profile)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    preview.submit(lambda: self.plan)

    def test_unsupported_spare_is_discarded_and_foreground_remains_available(self):
        with self.assertRaisesRegex(ValueError, "nonzero"):
            ResetPrefetch(Counter, PrefixCache(0))
        env = Counter()
        env.capabilities = lambda: CapabilityOffer(1)

        def fail():
            raise OSError("failed close")

        env.close = fail
        preview = ResetPrefetch(lambda: env, self.cache)
        preview.submit(lambda: self.plan)
        profile = preview.close()
        self.assertEqual((profile["failed"], profile["close_errors"]), (1, 1))
        self.assertEqual(self.cache.bytes, 0)
        self.assertEqual(self.prepare(self.open("a", Counter()))["source"], "miss")

    def test_reset_inputs_remain_reusable(self):
        class Mutable(Counter):
            def reset(self, seed, options):
                return super().reset(seed, {"offset": options.pop("offset")})

            def step(self, action):
                return super().step(action.pop("delta"))

        plan = ResetPlan("mut", 11, {"offset": 2}, ({"delta": 6},))
        key = plan.key()
        self.prepare(self.open("a", Mutable()), plan)
        self.assertEqual(plan.key(), key)
        self.assertEqual(self.prepare(self.open("b", Mutable()), plan)["source"], "hit")
