"""SK-09: Security headers, CSP, CORS and cross-site POSTs.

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


class HeaderTests(unittest.TestCase):
    def test_page_carries_a_strict_csp_and_hardening_headers(self):
        with running_server() as port:
            status, headers, body = request(port, "GET", "/")
        self.assertEqual(status, 200)
        csp = headers.get("content-security-policy", "")
        for directive in ("default-src 'self'", "object-src 'none'", "frame-ancestors 'none'", "base-uri 'none'"):
            self.assertIn(directive, csp)
        self.assertNotIn("'unsafe-inline'", csp.split("script-src", 1)[1].split(";", 1)[0])
        self.assertEqual(headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(headers.get("x-frame-options"), "DENY")
        self.assertEqual(headers.get("referrer-policy"), "no-referrer")
        self.assertNotIn("Python", headers.get("server", ""))

    def test_inline_scripts_match_the_csp_hashes(self):
        """Hashes must be over the text a browser sees: newlines normalized to LF.

        A Windows checkout serves index.html with CRLF; hashing the raw bytes
        produced a CSP that blocked every inline script in a real browser.
        """
        import base64
        import hashlib
        import re

        with running_server() as port:
            for page in ("/",):  # the live version has no replay page
                _, headers, body = request(port, "GET", page)
                csp = headers["content-security-policy"]
                scripts = re.findall(rb"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", body, re.S)
                self.assertTrue(scripts, page)
                for script in scripts:
                    as_browser_sees = script.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                    digest = base64.b64encode(hashlib.sha256(as_browser_sees).digest()).decode()
                    self.assertIn(f"'sha256-{digest}'", csp, page)

    def test_csp_hash_ignores_line_ending_style(self):
        from webservice.server import content_security_policy

        lf = b"<p>x</p><script>\nlet a = 1;\nlet b = 2;\n</script>"
        self.assertEqual(content_security_policy(lf), content_security_policy(lf.replace(b"\n", b"\r\n")))

    def test_json_responses_are_hardened_too(self):
        with running_server() as port:
            _, headers, _ = request(port, "GET", "/job/0")
        self.assertEqual(headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(headers.get("cache-control"), "no-store")

    def test_no_cors_grant_to_foreign_origins(self):
        with running_server() as port:
            _, headers, _ = request(port, "GET", "/job/0", headers={"Origin": "https://evil.example"})
        self.assertNotIn("access-control-allow-origin", headers)

    def test_cross_site_posts_are_refused(self):
        with running_server() as port:
            status, _, _ = request(port, "POST", "/predict", b'{"frames": [{}]}',
                                   {"Content-Type": "text/plain", "Origin": "https://evil.example"})
            self.assertEqual(status, 403)
            body, headers = multipart("clip.mp4", MP4_HEADER)
            status, _, _ = request(port, "POST", "/analyze_upload", body,
                                   {**headers, "Origin": "https://evil.example"})
            self.assertEqual(status, 403)

    def test_same_origin_and_originless_posts_still_work(self):
        with running_server() as port:
            body = b'{"session": "same-origin-1", "frames": []}'
            status, _, _ = request(port, "POST", "/stream", body, {"Content-Type": "application/json",
                                                                 "Origin": f"http://127.0.0.1:{port}"})
            self.assertEqual(status, 200)
            status, _, _ = request(port, "POST", "/stream", body, {"Content-Type": "application/json"})
            self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
