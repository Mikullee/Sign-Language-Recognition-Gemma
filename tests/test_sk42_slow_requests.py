"""SK-08: Oversized bodies are refused and stalled connections are dropped.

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


class OversizeTests(unittest.TestCase):
    def test_oversized_json_is_refused(self):
        from webservice.server import MAX_JSON_BYTES

        with running_server() as port:
            for route in ("/predict", "/stream"):
                status, _, _ = request(port, "POST", route, b"",
                                       {"Content-Type": "application/json", "Content-Length": str(MAX_JSON_BYTES + 1)})
                self.assertIn(status, (400, 413), route)

    def test_a_stalled_request_is_dropped(self):
        import time

        with running_server(timeout=1.0) as port:
            client = socket.create_connection(("127.0.0.1", port), timeout=10)
            client.sendall(b"POST /predict HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{")
            started = time.monotonic()
            try:
                client.recv(1024)
            except OSError:
                pass
            elapsed = time.monotonic() - started
            client.close()
        self.assertLess(elapsed, 5.0, "the server kept a stalled connection open")

    def test_default_handler_timeout_is_set(self):
        from webservice.server import REQUEST_TIMEOUT_SECONDS, Handler

        self.assertEqual(Handler.timeout, REQUEST_TIMEOUT_SECONDS)
        self.assertGreater(REQUEST_TIMEOUT_SECONDS, 0)


if __name__ == "__main__":
    unittest.main()
