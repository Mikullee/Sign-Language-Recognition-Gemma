"""SK-04: File names and server messages are escaped before innerHTML.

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


class PageEscapingTests(unittest.TestCase):
    """Uploaded file names and server messages reach innerHTML in the page."""

    PAGE = ROOT / "webservice" / "static" / "index.html"

    def test_video_title_is_escaped(self):
        source = self.PAGE.read_text(encoding="utf-8")
        start = source.index("function renderVideo(")
        body = source[start : source.index("\n}", start)]
        self.assertIn("esc((title", body)

    def test_server_text_is_escaped_before_say(self):
        import re

        source = self.PAGE.read_text(encoding="utf-8")
        self.assertIn("function esc(", source)
        unescaped = re.findall(r"say\([^;]*\$\{(?!esc\()(?:j\.error|e\.message)[^}]*\}", source)
        unescaped += re.findall(r"say\([^;]*,\s*d\.message\b", source)
        self.assertEqual(unescaped, [], "server- or user-controlled text reaches innerHTML unescaped")


if __name__ == "__main__":
    unittest.main()
