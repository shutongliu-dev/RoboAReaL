"""Test the session lifecycle without importing a model server."""

import asyncio
from threading import Lock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from roboareal.inference.session_start import SessionStarts, StartRejected


class SessionStartTests(unittest.TestCase):
    def setUp(self):
        def allocate(request):
            sid = request.task_id + "-0"
            self.server._session_cache[sid] = object()
            return NS(session_id=sid, api_key="private")

        self.server = NS(
            _session_cache={},
            _session_invalid_tool_errors={},
            _lock=Lock(),
            _remove_api_keys_for_session=Mock(),
            start_session=Mock(side_effect=allocate),
        )
        self.starts = SessionStarts(self.server)
        self.request = NS(task_id="one", metadata={})

    def test_simultaneous_retries_only_until_acknowledgment(self):
        async def start():
            await asyncio.sleep(0)
            return self.starts.allocate(self.request)

        async def duplicate():
            return await asyncio.gather(start(), start(), start())

        with self.starts.episode("one") as opening:
            replies = asyncio.run(duplicate())
            self.assertTrue(all(r is replies[0] for r in replies))
            self.assertNotIn("private", repr(opening))
            with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                opening.acknowledge("wrong")
            with self.assertRaises(StartRejected):
                self.starts.allocate(NS(task_id="one", metadata={"changed": True}))
            opening.acknowledge("one-0")
            self.assertIsNone(opening.reply)
            with self.assertRaises(StartRejected) as acked:
                self.starts.allocate(self.request)
            self.assertEqual(acked.exception.status, 409)
        with self.assertRaises(StartRejected) as closed:
            self.starts.allocate(self.request)
        self.assertEqual(closed.exception.status, 409)
        self.server.start_session.assert_called_once()
        self.server._remove_api_keys_for_session.assert_called_once_with("one-0")

    def test_expiry_does_not_consume_another_grant(self):
        with self.starts.episode("one"):
            self.starts.allocate(self.request)
            del self.server._session_cache["one-0"]
            with self.assertRaises(StartRejected) as gone:
                self.starts.allocate(self.request)
            self.assertEqual(gone.exception.status, 410)
        self.server.start_session.assert_called_once()

    def test_cancellation_after_commit_preserves_other_sessions(self):
        with self.starts.episode("two"):
            self.starts.allocate(NS(task_id="two"))
            with self.assertRaises(asyncio.CancelledError):
                with self.starts.episode("one") as opening:
                    self.starts.allocate(self.request)
                    self.server._session_invalid_tool_errors["one-0"] = "bad tool"
                    raise asyncio.CancelledError
            self.assertIsNone(opening.reply)
            self.assertEqual(set(self.starts.pending), {"two"})
            self.assertEqual(set(self.server._session_cache), {"two-0"})
            self.assertFalse(self.server._session_invalid_tool_errors)
            self.server._remove_api_keys_for_session.assert_called_once_with("one-0")

    def test_native_rejection_before_allocation_can_be_retried(self):
        create = self.server.start_session.side_effect
        with self.starts.episode("one") as opening:
            self.server.start_session.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                self.starts.allocate(self.request)
            self.assertIsNone(opening.session_id)
            self.server.start_session.side_effect = create
            self.starts.allocate(self.request)
            with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                with self.starts.episode("one"):
                    self.fail("Duplicate task replaced a live session")
            opening.acknowledge("one-0")
        self.assertFalse(self.starts.pending)
