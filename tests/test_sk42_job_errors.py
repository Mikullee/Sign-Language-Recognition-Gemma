"""SK-02: A failed video job must not reveal server paths.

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


class JobErrorTests(unittest.TestCase):
    def test_a_failed_job_does_not_reveal_server_paths(self):
        from webservice import server

        job_id = server.create_job("x.mp4")
        secret = Path(tempfile.gettempdir()) / "tmp_secret_path"
        with mock.patch.object(
            server, "run_video_job", side_effect=RuntimeError(f"cannot open video: {secret}")
        ):
            server._run_queued(SimpleNamespace(), job_id, secret, True, None)
        error = server.read_job(job_id)["error"]
        self.assertNotIn(str(secret), error)
        self.assertNotIn(tempfile.gettempdir(), error)


if __name__ == "__main__":
    unittest.main()
