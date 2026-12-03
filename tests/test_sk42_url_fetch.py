"""SK-05: /analyze_url: off by default; when on, no internal targets and no argument injection.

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


class UrlFetchTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with running_server() as port:
            status, _, raw = request(port, "POST", "/analyze_url", b'{"url": "http://127.0.0.1/"}',
                                     {"Content-Type": "application/json"})
        self.assertEqual(status, 400)
        self.assertIn("disabled", json.loads(raw)["message"])

    def test_internal_addresses_are_refused(self):
        from webservice.server import validate_fetch_url

        for url in (
            "http://127.0.0.1/v.mp4",
            "http://localhost:8642/health",
            "http://[::1]/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0/",
            "file:///etc/passwd",
            "ftp://example.com/",
            "http:///nohost",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_fetch_url(url)

    def test_public_address_is_allowed(self):
        from webservice.server import validate_fetch_url

        fake = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        with mock.patch("webservice.server.socket.getaddrinfo", return_value=fake):
            validate_fetch_url("https://video.example/watch?v=1")

    def test_a_name_resolving_to_a_private_address_is_refused(self):
        from webservice.server import validate_fetch_url

        fake = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))]
        with mock.patch("webservice.server.socket.getaddrinfo", return_value=fake):
            with self.assertRaises(ValueError):
                validate_fetch_url("https://intranet.example/")

    def test_yt_dlp_arguments_cannot_be_injected(self):
        from webservice import server

        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["shell"] = kwargs.get("shell", False)
            Path(argv[argv.index("-o") + 1].replace("%(ext)s", "mp4")).write_bytes(b"x")
            return SimpleNamespace(returncode=0)

        url = "https://video.example/a;rm -rf /?x=$(id)&--exec=calc"
        with mock.patch.object(server.shutil, "which", return_value="yt-dlp"), \
             mock.patch.object(server, "validate_fetch_url"), \
             mock.patch.object(server.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(server, "enqueue") as enqueue, \
             running_server(_stub_config(allow_url_fetch=True)) as port:
            status, _, raw = request(port, "POST", "/analyze_url", json.dumps({"url": url}).encode(),
                                     {"Content-Type": "application/json"})
        self.assertEqual(status, 200, raw)
        argv = captured["argv"]
        self.assertFalse(captured["shell"])
        self.assertEqual(argv[-1], url, "the URL must be one argv element, never split")
        self.assertEqual(argv[-2], "--", "options must end before the URL")
        self.assertIn("--ignore-config", argv)
        self.assertIn("--max-filesize", argv)
        job_dir = enqueue.call_args.args[1].parent
        shutil.rmtree(job_dir, ignore_errors=True)

    def test_oversized_url_body_is_refused(self):
        from webservice import server

        with mock.patch.object(server.shutil, "which", return_value="yt-dlp"), \
             running_server(_stub_config(allow_url_fetch=True)) as port:
            status, _, _ = request(
                port, "POST", "/analyze_url", b"",
                {"Content-Type": "application/json", "Content-Length": str(10 * 1024 * 1024)},
            )
        self.assertIn(status, (400, 413))

    def test_download_directory_is_removed_after_the_job(self):
        from webservice import server

        folder = Path(tempfile.mkdtemp(prefix="sk42-url-"))
        video = folder / "video.mp4"
        video.write_bytes(b"x")
        job_id = server.create_job("u")
        with mock.patch.object(server, "run_video_job"):
            server._run_queued(SimpleNamespace(), job_id, video, True, folder)
        self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
