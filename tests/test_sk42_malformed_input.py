"""SK-06: Malformed input must give a 4xx, never a 500 with Python internals.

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


class MalformedInputTests(unittest.TestCase):
    CASES = [
        ("/predict", b"[]"),
        ("/predict", b'"text"'),
        ("/predict", b"null"),
        ("/predict", b'{"frames": [{"timestamp": null, "pose": 1}], "x": 1}'),
        ("/predict", b'{"frames": [{"timestamp": {}}]}'),
        ("/predict", b"[" * 50000 + b"]" * 50000),
        ("/stream", b"[]"),
        ("/stream", b'{"session": "abcdefgh", "frames": 5}'),
        ("/stream", b'{"session": "abcdefgh", "frames": [{"timestamp": {}}]}'),
        ("/stream", b'{"session": "abcdefgh", "frames": [{"timestamp": [1]}]}'),
    ]

    def test_bad_payloads_never_cause_a_500(self):
        """Each of these returned 500 with a Python exception message at 39b1a11.

        A null timestamp is now tolerated (30 fps spacing), so that one may be
        200; everything else must be a 4xx.
        """
        tolerated = {b'{"frames": [{"timestamp": null, "pose": 1}], "x": 1}'}
        with running_server() as port:
            for route, body in self.CASES:
                with self.subTest(route=route, body=body[:40]):
                    status, _, raw = request(port, "POST", route, body, {"Content-Type": "application/json"})
                    if body in tolerated:
                        self.assertLess(status, 500, raw[:120])
                    else:
                        self.assertTrue(400 <= status < 500, f"{status} {raw[:120]!r}")

    def test_unexpected_errors_do_not_leak_details(self):
        from webservice import server

        boom = RuntimeError(r"C:\internal\secret.py line 42 'list' object has no attribute")
        with mock.patch.object(server, "predict_payload", side_effect=boom), running_server() as port:
            status, _, raw = request(port, "POST", "/predict", b'{"frames": [{}]}',
                                     {"Content-Type": "application/json"})
        self.assertEqual(status, 500)
        message = json.loads(raw)["message"]
        self.assertNotIn("secret", message)
        self.assertNotIn("attribute", message)


if __name__ == "__main__":
    unittest.main()
