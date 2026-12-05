"""SK-R: Items assessed as already safe, pinned so they stay that way (job ids, static paths).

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


class JobIdTests(unittest.TestCase):
    def test_job_ids_are_random_128_bit_and_not_listed(self):
        from webservice.server import create_job

        ids = {create_job("t") for _ in range(200)}
        self.assertEqual(len(ids), 200)
        self.assertTrue(all(len(i) == 32 and int(i, 16) >= 0 for i in ids))
        with running_server() as port:
            self.assertEqual(request(port, "GET", "/job/0")[0], 404)
            self.assertEqual(request(port, "GET", "/jobs")[0], 404)


class SensitivePathTests(unittest.TestCase):
    PATHS = [
        "/server.py", "/../server.py", "/..\\server.py", "/%2e%2e/server.py",
        "/../README.md", "/../../README.md", "/../../CLAUDE.md", "/../../recognition/config.py",
        "/vendor/mediapipe/../../server.py", "/vendor/mediapipe/..\\..\\server.py",
        "/../certs/server.key", "/C:/Windows/win.ini", "/../../logs/server.log",
    ]

    def _raw_get(self, port, path):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
            client.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
            data = b""
            while chunk := client.recv(65536):
                data += chunk
        return int(data.split(b" ", 2)[1]), data.split(b"\r\n\r\n", 1)[-1]

    def test_source_docs_logs_and_keys_are_not_served(self):
        with running_server() as port:
            for path in self.PATHS:
                with self.subTest(path=path):
                    status, body = self._raw_get(port, path)
                    self.assertIn(status, (400, 404))
                    self.assertNotIn(b"import ", body)
                    self.assertNotIn(b"PRIVATE KEY", body)

    def test_static_folder_holds_only_web_assets(self):
        allowed = {".html", ".mjs", ".js", ".css"}
        for path in (ROOT / "webservice" / "static").rglob("*"):
            if path.is_file():
                self.assertIn(path.suffix, allowed, f"unexpected file served from static/: {path.name}")


if __name__ == "__main__":
    unittest.main()
