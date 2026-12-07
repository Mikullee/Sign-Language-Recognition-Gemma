"""SK-07: /stream sessions are isolated, validated and bounded.

See docs/security/SecureKnee42-assessment.md.
"""

from __future__ import annotations

import http.client
import json
import shutil
import socket
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from secureknee42_harness import BUNDLE, MP4_HEADER, ROOT, _stub_config, multipart, request, running_server


class StreamIsolationTests(unittest.TestCase):
    def test_missing_session_id_is_rejected_rather_than_shared(self):
        with running_server() as port:
            for body in (b'{"frames": []}', b'{"session": "", "frames": []}'):
                status, _, _ = request(port, "POST", "/stream", body, {"Content-Type": "application/json"})
                self.assertEqual(status, 400, body)

    def test_session_ids_with_odd_characters_are_rejected(self):
        with running_server() as port:
            for session in ("../x", "a b", "<script>", "x" * 65):
                body = json.dumps({"session": session, "frames": []}).encode()
                status, _, _ = request(port, "POST", "/stream", body, {"Content-Type": "application/json"})
                self.assertEqual(status, 400, session)

    def test_two_sessions_do_not_share_timestamps(self):
        with running_server() as port:
            first = {"session": "tab-one-1234", "reset": True, "frames": [{"timestamp": 50.0}]}
            second = {"session": "tab-two-5678", "reset": True, "frames": [{"timestamp": 1.0}]}
            request(port, "POST", "/stream", json.dumps(first).encode(), {"Content-Type": "application/json"})
            _, _, raw = request(port, "POST", "/stream", json.dumps(second).encode(),
                                {"Content-Type": "application/json"})
        self.assertTrue(json.loads(raw)["ok"])
        # The live state machine nudges non-increasing timestamps forward
        # instead of discarding them, so check the per-session clocks directly:
        # tab two must not inherit tab one's 50-second clock.
        from webservice import server
        self.assertEqual(server._STREAMS["tab-one-1234"]["last_timestamp"], 50.0)
        self.assertEqual(server._STREAMS["tab-two-5678"]["last_timestamp"], 1.0)

    def test_session_table_is_bounded(self):
        from webservice import server

        with mock.patch.object(server, "MAX_STREAM_SESSIONS", 3):
            server._STREAMS.clear()
            config = _stub_config().trigger_config
            for index in range(3):
                server._stream_session(f"cap-{index}", config, reset=True)
            with self.assertRaises(server.HttpError) as caught:
                server._stream_session("cap-overflow", config, reset=True)
            self.assertEqual(caught.exception.status, 503)
            server._stream_session("cap-0", config, reset=False)  # existing sessions keep working
        server._STREAMS.clear()

    def test_page_uses_a_cryptographic_session_id(self):
        source = (ROOT / "webservice" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("autoSession = Math.random()", source)
        self.assertIn("crypto.getRandomValues", source)


if __name__ == "__main__":
    unittest.main()
