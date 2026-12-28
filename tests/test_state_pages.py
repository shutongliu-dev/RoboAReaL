import os
import random
import tempfile
import unittest
from pathlib import Path

from roboareal.states import StateStore, digest
from roboareal.state_pages import MAGIC


class DeltaStateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = StateStore(self.root / "source", dedup="pages")
        self.target = StateStore(self.root / "target", dedup="pages")
        data = random.Random(5).randbytes(9000).hex()
        self.state = dict(
            contract="sim",
            node="root",
            context=["start"],
            physical={"vector": [1, 2, 3], "rng": data},
            observations=[{"rgb": data}],
            controller={"pos": 3},
            tools={"n": 1},
            rng={"seed": 9},
            policy_revision=4,
        )
        self.first = self.source.save(**self.state)
        self.child = self.source.save(
            **dict(self.state, node="child", parent=self.first, controller={"pos": 4})
        )

    def test_digests_match_existing_schema_and_forks_are_independent(self):
        plain = StateStore(self.root / "plain")
        self.assertEqual(plain.save(**self.state), self.first)
        root = self.source.load(self.first)
        self.assertEqual(digest(root), self.first)
        root["observations"][0]["rgb"] = None
        self.assertTrue(self.source.load(self.child)["observations"][0]["rgb"])
        self.assertEqual(self.source.cache_stats()["pages"]["unique_writes"], 2)
        self.assertEqual(self.source.cache_stats()["pages"]["reuses"], 2)
        self.assertEqual(self.source.page_ids([self.first]), self.source.page_ids([self.child]))

    def test_delta_wire_requires_compatible_pages_and_ancestor(self):
        initial = self.source.export(self.first, known_pages=())
        self.assertTrue(initial.startswith(MAGIC))
        self.target.ingest(self.first, initial)
        pages = self.target.page_ids([self.first])
        delta = self.source.export(self.child, known=[self.first], known_pages=pages)
        self.assertLess(len(delta) * 10, len(initial))
        empty = StateStore(self.root / "empty")
        with self.assertRaisesRegex(ValueError, "Missing advertised"):
            empty.ingest(self.child, delta)
        self.assertFalse(empty.path(self.child).exists())
        self.target.ingest(self.child, delta)
        self.assertEqual(self.source.load(self.child), self.target.load(self.child))
        empty.ingest(self.child, self.source.export(self.child, known_pages=()))
        self.assertEqual(self.source.load(self.child), empty.load(self.child))
        self.assertEqual(empty.load(self.first), self.target.load(self.first))

    def test_corruption_is_detected_without_writing_the_lineage(self):
        wire = self.source.export(self.child, known_pages=())
        for invalid in (wire[:-1], wire + b"*", wire[:-1] + bytes([wire[-1] ^ 1])):
            with self.assertRaises(ValueError):
                self.target.ingest(self.child, invalid)
            self.assertFalse(self.target.path(self.child).exists())
            self.assertFalse(self.target.path(self.first).exists())
        self.source.load(self.child)
        next(self.source.root.glob("*.page")).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.source.load(self.child)

    def test_gc_does_not_remove_shared_pages_while_pinned(self):
        with self.source.pin(self.child):
            self.assertEqual(self.source.collect([]), {})
            self.source.load(self.first)
        self.assertNotIn(".page", self.source.collect([self.first]))
        self.assertEqual(self.source.collect([])[".page"], 2)

    def test_page_split_reuses_old_segments_and_checks_uncompressed_size(self):
        x = os.urandom(70000).hex()
        one = self.source.save(**dict(self.state, observations=[x]))
        two = self.source.save(**dict(self.state, observations=[x[:-4] + "!!!!"]))
        a = self.source.page_ids([one])
        b = self.source.page_ids([two])
        self.assertEqual(len(a - b), 1)
        self.assertGreaterEqual(len(a & b), 3)
        small = StateStore(self.root / "small", transfer_bytes=150)
        for wire in [self.source.export(one, known_pages=()), self.source.export(one)]:
            with self.assertRaises(ValueError):
                small.ingest(one, wire)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            StateStore(self.root / "invalid", dedup="unknown")

    def test_wrapped_environment_keeps_the_same_rng_page_after_motion(self):
        initial = dict(self.state, physical={"physical": self.state["physical"], "fixture": "a"})
        updated = dict(self.state, physical={"physical": dict(self.state["physical"], vector=[4, 5, 6])})
        before, after = self.source.save(**initial), self.source.save(**updated)
        self.assertNotEqual(before, after)
        self.assertEqual(self.source.page_ids([before]), self.source.page_ids([after]))
        self.target.ingest(after, self.source.export(after, known_pages=()))
        self.assertEqual(self.target.load(after)["physical"], updated["physical"])

    def test_wire_checks_aggregate_expansion_including_repeated_pages(self):
        repeated = ["a" * 31000] * 100
        key = self.source.save(**dict(self.state, observations=repeated))
        wire = self.source.export(key, known_pages=())
        small = StateStore(self.root / "tiny", transfer_bytes=100000)
        self.assertLess(len(wire), small.transfer_bytes)
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            small.ingest(key, wire)
        self.assertFalse(small.path(key).exists())
