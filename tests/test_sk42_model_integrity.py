"""SK-10: An externally pinned manifest digest catches a rewritten manifest.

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


@unittest.skipUnless((BUNDLE / "best_model.pt").is_file(), "runtime bundle not present")
class PinnedManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sk42-bundle-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bundle = self.tmp / "bundle"
        shutil.copytree(BUNDLE, self.bundle)

    def _manifest_digest(self):
        from recognition.transformer.recognizer import sha256_canonical_text_file

        return sha256_canonical_text_file(self.bundle / "integrity_manifest.sha256")

    def test_rewritten_manifest_is_caught_when_pinned(self):
        from recognition.transformer.recognizer import (
            IntegrityError,
            bundle_digest,
            verify_integrity_manifest,
        )

        pinned = self._manifest_digest()
        verify_integrity_manifest(self.bundle, expected_manifest_sha256=pinned)

        weights = self.bundle / "best_model.pt"
        data = bytearray(weights.read_bytes())
        data[len(data) // 2] ^= 0x01
        weights.write_bytes(bytes(data))
        manifest = self.bundle / "integrity_manifest.sha256"
        lines = [
            f"{bundle_digest(self.bundle, 'best_model.pt')}  best_model.pt" if "best_model.pt" in line else line
            for line in manifest.read_text(encoding="ascii").splitlines()
        ]
        manifest.write_text("\n".join(lines) + "\n", encoding="ascii")

        verify_integrity_manifest(self.bundle)  # the unpinned check is fooled by design
        with self.assertRaisesRegex(IntegrityError, "pinned"):
            verify_integrity_manifest(self.bundle, expected_manifest_sha256=pinned)

    def test_server_refuses_to_start_with_a_wrong_pin(self):
        from recognition.transformer.recognizer import IntegrityError
        from webservice.server import main

        with self.assertRaises(IntegrityError):
            main(["--http", "--host", "127.0.0.1", "--bundle", str(self.bundle),
                  "--expected-manifest-sha256", "0" * 64])


if __name__ == "__main__":
    unittest.main()
