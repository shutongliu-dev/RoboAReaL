import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from recipes.rua.pi05 import decode_frame
from recipes.rua.pi05_service import provision
from roboareal.resource_plane import ResourceGateway


class ServiceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_frame_digest_fences_overwritten_slots(self):
        with TemporaryDirectory() as tmp:
            data = b"a" * (512 * 512 * 3)
            path = Path(tmp) / "2"
            path.write_bytes(data)
            header = {"rgb_slot": 2, "rgb_hash": hashlib.sha256(data).hexdigest()}
            slots = {}
            self.assertEqual(decode_frame(header, path.parent, slots).shape, (512, 512, 3))
            with path.open("r+b") as f:
                f.write(b"b")
            with self.assertRaisesRegex(ValueError, "Stale"):
                decode_frame(header, path.parent, slots)
            with self.assertRaisesRegex(ValueError, "Invalid"):
                decode_frame({"rgb_slot": "../2"}, path.parent, slots)
            slots.clear()

    @patch("recipes.rua.pi05_service.connect")
    def test_padding_never_issues_extra_simulator_actions(self, connect):
        gateway = ResourceGateway()
        self.addCleanup(gateway.close)
        gateway.attach_scheduler({"vla": 1})
        options = dict(
            python="pi", source="root", checkpoint="model", gpus=["3"], max_batch=4, fixed_shape=True
        )
        connect.return_value.exchange.side_effect = [dict(backend="gpu"), dict(chunks=[1, 2, 3, 4])]
        directory, actor = provision(gateway, Path("."), options)
        item = {"seed": 4}
        self.assertEqual(actor(item, session_id="first"), 1)
        self.assertEqual(connect.return_value.exchange.call_args.args[0]["items"], [item] * 4)
        self.assertEqual(actor.profile()["calls"], 1)
        gateway.close()
        self.assertFalse(directory.exists())
        connect.return_value.close.assert_called_once()
