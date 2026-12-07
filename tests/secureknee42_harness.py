"""Shared helpers for the SecureKnee42 tests (tests/test_sk42_*.py).

Everything here runs in-process or on 127.0.0.1; nothing reaches the network.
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

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts" / "realtime" / "best_current"

def _stub_config(**overrides):
    # The live service runs the v13 AutoTriggerEngine, configured from this file
    # by default (webservice.server --trigger-config).
    from recognition.realtime.auto_trigger import load_auto_trigger_config

    DEFAULT_TRIGGER_CONFIG = Path("configs") / "auto_trigger_knee_v1.json"

    fields = dict(
        recognizer=None,
        trigger_config=load_auto_trigger_config(ROOT / DEFAULT_TRIGGER_CONFIG),
        allow_url_fetch=False,
        vendor_dir=ROOT / "webservice" / "vendor" / "mediapipe",
        hand_model=None,
        pose_model=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@contextmanager
def running_server(config=None, **handler_attributes):
    from http.server import ThreadingHTTPServer

    from webservice.server import Handler

    attributes = {"config": config or _stub_config(), **handler_attributes}
    handler = type("TestHandler", (Handler,), attributes)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()


def request(port, method, path, body=b"", headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    finally:
        connection.close()


def multipart(filename: str, payload: bytes, part_type: str = "video/mp4") -> tuple[bytes, dict]:
    boundary = "SecureKnee42Boundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {part_type}\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    return body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


MP4_HEADER = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
