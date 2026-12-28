import tempfile
import unittest
from pathlib import Path

from roboareal.backends.publication import (
    active_binding,
    binding_path,
    loopback_address,
    make_binding,
    read_binding,
    store_json,
)


class PolicyPublicationTests(unittest.TestCase):
    def test_failed_serialization_keeps_previous_record_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "active.json"
            store_json(path, {"alias": "v1"})
            previous = path.read_bytes()
            with self.assertRaises(TypeError):
                store_json(path, {"alias": "v2", "payload": object()})
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(root.iterdir()), [path])

    def test_old_alias_remains_pinned_when_admission_advances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v1 = make_binding("roboareal-v1", 1, "a" * 64, root)
            v2 = make_binding("roboareal-v2", 2, "b" * 64, root)
            old = binding_path(root, v1["alias"])
            store_json(old, v1, immutable=True)
            store_json(root / "active.json", {"alias": v1["alias"]})
            store_json(binding_path(root, v2["alias"]), v2, immutable=True)
            self.assertEqual(active_binding(root), v1)
            store_json(root / "active.json", {"alias": v2["alias"]})
            self.assertEqual(active_binding(root), v2)
            self.assertEqual(read_binding(root, v1["alias"]), v1)
            with self.assertRaises(FileExistsError):
                store_json(old, v2, immutable=True)
            self.assertEqual(read_binding(root, v1["alias"]), v1)

    def test_publisher_endpoint_is_local_and_unambiguous(self):
        self.assertEqual(loopback_address("http://127.0.0.1:29991"), "127.0.0.1:29991")
        for unsafe in (
            "https://127.0.0.1:29991",
            "http://0.0.0.0:29991",
            "http://127.0.0.1:29991/v1",
            "http://user@127.0.0.1:29991",
        ):
            with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                loopback_address(unsafe)
