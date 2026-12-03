"""SK-01: /analyze_upload: extension, declared type, container signature, size and temp-file cleanup.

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


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sk42-upload-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        original = tempfile.mkstemp
        patcher = mock.patch(
            "webservice.server.tempfile.mkstemp",
            side_effect=lambda *a, **k: original(*a, **{**k, "dir": str(self.tmp)}),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        queue = mock.patch("webservice.server.enqueue")
        self.enqueue = queue.start()
        self.addCleanup(queue.stop)

    def _post(self, port, body, headers):
        return request(port, "POST", "/analyze_upload", body, headers)

    def test_malformed_multipart_leaves_no_temp_file(self):
        with running_server() as port:
            note = b'--B\r\nContent-Disposition: form-data; name="note"\r\n\r\nhi\r\n--B--\r\n'
            status, _, _ = self._post(port, note, {"Content-Type": "multipart/form-data; boundary=B"})
            self.assertEqual(status, 400)
            status, _, _ = self._post(port, b"x" * 64, {"Content-Type": "multipart/form-data"})
            self.assertEqual(status, 400)
        self.assertEqual(list(self.tmp.iterdir()), [], "a rejected upload left a temp file behind")

    def test_wrong_extension_is_rejected_and_removed(self):
        with running_server() as port:
            body, headers = multipart("tool.exe", b"MZ" + b"\0" * 64)
            status, _, _ = self._post(port, body, headers)
        self.assertEqual(status, 400)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.enqueue.assert_not_called()

    def test_text_renamed_to_mp4_is_rejected_by_content(self):
        with running_server() as port:
            body, headers = multipart("fake.mp4", b"this is plain text, not a video")
            status, _, raw = self._post(port, body, headers)
        self.assertEqual(status, 400, raw)
        self.assertIn("video", json.loads(raw)["message"])
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.enqueue.assert_not_called()

    def test_non_video_part_type_is_rejected(self):
        with running_server() as port:
            body, headers = multipart("clip.mp4", MP4_HEADER, part_type="text/html")
            status, _, _ = self._post(port, body, headers)
        self.assertEqual(status, 400)
        self.enqueue.assert_not_called()

    def test_real_container_signatures_are_accepted(self):
        samples = {
            "clip.mp4": MP4_HEADER,
            "clip.mov": b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 64,
            "old.mov": b"\x00\x00\x00\x08wide" + b"\x00" * 64,
            "clip.webm": b"\x1a\x45\xdf\xa3" + b"\x00" * 64,
            "clip.mkv": b"\x1a\x45\xdf\xa3" + b"\x00" * 64,
            "clip.avi": b"RIFF\x00\x00\x00\x00AVI LIST" + b"\x00" * 64,
        }
        with running_server() as port:
            for name, payload in samples.items():
                part_type = "application/octet-stream" if name.endswith(".mkv") else "video/mp4"
                body, headers = multipart(name, payload, part_type=part_type)
                status, _, raw = self._post(port, body, headers)
                self.assertEqual(status, 200, f"{name}: {raw!r}")
        self.assertEqual(self.enqueue.call_count, len(samples))

    def test_an_aborted_upload_leaves_no_temp_file(self):
        """A client that resets mid-body used to leave everything it had sent on disk."""
        import struct
        import time

        with running_server() as port:
            client = socket.create_connection(("127.0.0.1", port), timeout=10)
            body, headers = multipart("clip.mp4", MP4_HEADER + b"\0" * 512 * 1024)
            client.sendall(
                b"POST /analyze_upload HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + f"Content-Type: {headers['Content-Type']}\r\nContent-Length: {len(body) * 20}\r\n\r\n".encode()
                + body[:-64]
            )
            time.sleep(0.5)
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client.close()  # RST rather than FIN
            deadline = time.monotonic() + 5
            while list(self.tmp.iterdir()) and time.monotonic() < deadline:
                time.sleep(0.1)
        self.assertEqual(list(self.tmp.iterdir()), [], "an aborted upload left its partial file behind")
        self.enqueue.assert_not_called()

    def test_oversized_upload_is_refused_before_reading(self):
        from webservice.server import MAX_UPLOAD_BYTES

        with running_server() as port:
            status, _, _ = request(
                port,
                "POST",
                "/analyze_upload",
                b"",
                {"Content-Type": "multipart/form-data; boundary=B", "Content-Length": str(MAX_UPLOAD_BYTES + 1)},
            )
        self.assertIn(status, (400, 413))
        self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
