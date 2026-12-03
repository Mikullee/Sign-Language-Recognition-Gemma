"""Browser test service for the Knee42 Transformer recognizer.

Serves a single page that can recognize signing three ways:

  camera   MediaPipe runs in the browser; only landmark coordinates are POSTed
           to ``/predict``.  The video never leaves the viewer's machine.
  upload   a video file is tracked server-side, split on wrist motion, and each
           segment scored.  Queued, because one MediaPipe tracker cannot be shared.
  link     the same, after fetching the URL with yt-dlp (optional dependency).

Standard library only, apart from the recognition package itself.  Run with:

    python -m webservice.server --port 8642

TLS is required for network access because browsers only expose ``getUserMedia``
on a secure origin.  Local loopback testing may use ``--http`` because browsers
treat localhost as a secure context.  Otherwise a self-signed certificate is
generated on first start if ``openssl`` is available, or pass a certificate pair.

There is no authentication.  Anyone who can reach the port can use it, so bind
it to a trusted network or put it behind a reverse proxy that authenticates.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from recognition.config import preview_paths
from recognition.transformer.landmarks import HAND_LANDMARKS, POSE_LANDMARKS, TrackedFrame
from recognition.transformer.live_trigger import load_web_trigger_config
from recognition.transformer.recognizer import Knee42TransformerRecognizer
from recognition.transformer.segmentation import analyze_frames, analyze_video


HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DEFAULT_TRIGGER_CONFIG = Path("configs") / "auto_trigger_knee_web_live.json"

MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_VIDEO_SECONDS = 180.0
JOB_TTL_SECONDS = 3600
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
DOWNLOAD_TIMEOUT = 150
#: /analyze_url only ever carries {"url": "..."}; nothing legitimate is larger.
MAX_URL_JSON_BYTES = 64 * 1024
#: Idle seconds a connection may sit between reads before it is dropped, so a
#: client that opens a request and never finishes it cannot hold a thread forever.
REQUEST_TIMEOUT_SECONDS = 60
#: Upper bound on live /stream state machines; each one keeps a pre-roll buffer.
MAX_STREAM_SESSIONS = 256
STREAM_SESSION_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")


class HttpError(Exception):
    """A request failure with a specific status code and a client-safe message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class ServiceConfig:
    """Everything the handler needs that is not global state."""

    def __init__(self, args: argparse.Namespace) -> None:
        paths = preview_paths()
        self.bundle_dir = args.bundle or paths.runtime_bundle_dir
        self.hand_model = args.hand_model or paths.hand_model
        self.pose_model = args.pose_model or paths.pose_model
        self.vendor_dir = Path(
            args.vendor_dir or os.environ.get("SLR_WEB_VENDOR_DIR", HERE / "vendor" / "mediapipe")
        )
        self.allow_url_fetch = bool(args.allow_url_fetch)
        pinned = getattr(args, "expected_manifest_sha256", None) or os.environ.get(
            "SLR_EXPECTED_MANIFEST_SHA256"
        )
        self.recognizer = Knee42TransformerRecognizer(
            self.bundle_dir, expected_manifest_sha256=pinned or None
        )
        self.trigger_config = load_web_trigger_config(args.trigger_config)


# ── job queue: video analysis is slow and the tracker is not reentrant ────────

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_QUEUE: list[tuple[str, Path, bool, Path | None]] = []
_QUEUE_EVENT = threading.Event()


def create_job(title: str) -> str:
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "state": "queued",
            "phase": "waiting for a free tracker",
            "title": title,
            "done": 0,
            "total": 0,
            "result": None,
            "error": None,
            "created": time.time(),
        }
    return job_id


def update_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def read_job(job_id: str) -> dict | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def sweep_jobs() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    with _JOBS_LOCK:
        for job_id in [key for key, job in _JOBS.items() if job["created"] < cutoff]:
            _JOBS.pop(job_id, None)


def worker_loop(config: ServiceConfig) -> None:
    while True:
        _QUEUE_EVENT.wait()
        with _JOBS_LOCK:
            item = _QUEUE.pop(0) if _QUEUE else None
            if not _QUEUE:
                _QUEUE_EVENT.clear()
        if item is None:
            continue
        _run_queued(config, *item)


def _run_queued(
    config: ServiceConfig, job_id: str, path: Path, cleanup: bool, cleanup_dir: Path | None
) -> None:
    try:
        run_video_job(config, job_id, path)
    except ValueError as exc:
        # Our own validation messages ("no frames could be read ...") are safe to show.
        update_job(job_id, state="error", error=str(exc))
    except Exception:  # noqa: BLE001 - details go to the server log, not the page
        print(f"[job {job_id[:8]}] failed:\n{traceback.format_exc()}", flush=True)
        update_job(job_id, state="error", error="the video could not be processed")
    finally:
        if cleanup:
            path.unlink(missing_ok=True)
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)
        sweep_jobs()


def run_video_job(config: ServiceConfig, job_id: str, path: Path) -> None:
    update_job(job_id, state="running", phase="tracking with MediaPipe")

    def progress(done: int, total: int) -> None:
        update_job(job_id, done=done, total=total)

    result = analyze_video(
        path,
        config.recognizer,
        hand_model=config.hand_model,
        pose_model=config.pose_model,
        max_seconds=MAX_VIDEO_SECONDS,
        progress=progress,
    )
    update_job(job_id, state="done", phase="finished", result=result)


def enqueue(job_id: str, path: Path, cleanup: bool = True, cleanup_dir: Path | None = None) -> None:
    with _JOBS_LOCK:
        _QUEUE.append((job_id, path, cleanup, cleanup_dir))
    _QUEUE_EVENT.set()


# ── /predict: landmarks captured in the browser ──────────────────────────────


def _points(raw: Any, expected: int) -> np.ndarray | None:
    """Accept either a bare ``[[x, y, z], ...]`` list or MediaPipe's own wrapper.

    The page forwards Tasks API output largely as it arrives, so pose comes
    through as ``{"landmarks": [...]}`` while hands carry extra keys alongside
    their landmarks. Treating only the bare form as valid silently turns every
    real browser frame into a frame with no pose.
    """
    if raw is None:
        return None
    if isinstance(raw, dict):
        raw = raw.get("landmarks")
        if raw is None:
            return None
    try:
        array = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if array.ndim == 2 and array.shape == (expected, 3):
        return array
    return None


def frames_from_payload(raw_frames: list[dict]) -> list[TrackedFrame]:
    """Rebuild tracked frames from the browser's MediaPipe output.

    The page sends raw, un-flipped Tasks API output with handedness untouched --
    the same convention the training cache was built under.  Flipping or swapping
    sides in the page would put inference on a different distribution.
    """
    if not isinstance(raw_frames, list):
        raise ValueError("'frames' must be a list")
    frames: list[TrackedFrame] = []
    for index, entry in enumerate(raw_frames):
        if not isinstance(entry, dict):
            continue
        hands: dict[str, np.ndarray] = {}
        for hand in entry.get("hands") or []:
            if not isinstance(hand, dict):
                continue
            side = str(hand.get("handedness", "")).strip().capitalize()
            landmarks = _points(hand.get("landmarks"), HAND_LANDMARKS)
            if side in ("Left", "Right") and landmarks is not None:
                hands[side] = landmarks
        frames.append(
            TrackedFrame(
                index=index,
                timestamp=_timestamp(entry.get("timestamp"), index / 30.0),
                pose=_points(entry.get("pose"), POSE_LANDMARKS),
                hands=hands,
                pose_visibility=_pose_visibility(entry.get("pose")),
            )
        )
    return frames


def _timestamp(raw: Any, default: float) -> float:
    """A frame time in seconds; a missing or null value falls back to 30 fps spacing."""
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("frame timestamps must be numbers")
    return float(raw)


def load_json_object(raw: bytes) -> dict:
    """Parse a request body that must be a JSON object, as a 4xx on any failure."""
    try:
        payload = json.loads(raw.decode("utf-8"))
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply") from exc
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def _pose_visibility(raw):
    if not isinstance(raw, dict) or raw.get("visibility") is None:
        return None
    try:
        values = np.asarray(raw["visibility"], dtype=np.float32)
    except (TypeError, ValueError):
        return None
    return values if values.shape == (POSE_LANDMARKS,) else None


def predict_payload(config: ServiceConfig, payload: dict) -> dict:
    """Recognize one manually-recorded clip from the page's camera mode.

    The response carries both shapes on purpose. ``segments``/``whole`` is the
    analysis result the rest of the codebase speaks; ``top5`` and the timing
    fields are what static/index.html reads, and omitting them makes the page
    throw a TypeError that its own error handler misreports as a connection
    failure. tests/test_webservice.py parses the page for the field names so the
    two cannot drift apart again.
    """
    raw_frames = payload.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError("payload needs a non-empty 'frames' list")

    started = time.perf_counter()
    frames = frames_from_payload(raw_frames)
    if not frames:
        raise ValueError("no usable frames in the payload")
    converted = time.perf_counter()

    result = analyze_frames(frames, config.recognizer, topk=5)
    result["convert_ms"] = round((converted - started) * 1000, 1)
    result["infer_ms"] = round((time.perf_counter() - converted) * 1000, 1)
    # This path always feeds the training convention rather than detecting it;
    # see recognition/transformer/landmarks.py on why the left-shoulder sign
    # cannot serve as a mirror detector.
    result["mirror_mode"] = "fixed"
    whole = result.get("whole") or {}
    result["top5"] = whole.get("top", [])
    return result


# ── /stream: auto-trigger over a live browser session ────────────────────────

#: One auto-trigger state machine per browser tab. The machine is stateful --
#: it calibrates a rest reference and holds a pre-roll buffer -- so it has to
#: live across requests rather than being rebuilt per chunk.
_STREAMS: dict[str, dict[str, Any]] = {}
_STREAMS_LOCK = threading.Lock()
STREAM_TTL_SECONDS = 300


def _sweep_streams() -> None:
    cutoff = time.time() - STREAM_TTL_SECONDS
    with _STREAMS_LOCK:
        for key in [k for k, v in _STREAMS.items() if v["seen"] < cutoff]:
            _STREAMS.pop(key, None)


def _stream_session(session_id: str, trigger_config, *, reset: bool) -> dict[str, Any]:
    from recognition.transformer.live_trigger import WebAutoKnee42Controller

    _sweep_streams()
    with _STREAMS_LOCK:
        entry = _STREAMS.get(session_id)
        if entry is None and len(_STREAMS) >= MAX_STREAM_SESSIONS:
            raise HttpError(503, "too many live sessions; try again shortly")
        if entry is None or reset:
            entry = {
                "controller": WebAutoKnee42Controller(trigger_config, initial_mode="auto"),
                "segments": 0,
                "last_timestamp": None,
                "seen": time.time(),
                "lock": threading.Lock(),
                "failures": 0,
            }
            _STREAMS[session_id] = entry
        entry["seen"] = time.time()
        return entry


def stream_payload(config: "ServiceConfig", payload: dict) -> dict:
    """Feed one chunk of browser landmarks through this session's auto-trigger.

    The browser sends genuine timestamped observations. This Web controller is
    also used by recognition.evaluation.web_trigger_replay; it is deliberately
    distinct from the immutable legacy controller. Strict knee settings remain
    an engineering candidate until knee-protocol recordings validate them.
    """
    # Every tab must name its own session. A shared fallback id used to put all
    # clients that omitted it into one state machine, mixing their calibration.
    session_id = payload.get("session")
    if not isinstance(session_id, str) or not STREAM_SESSION_PATTERN.fullmatch(session_id):
        raise ValueError("'session' must be 1-64 characters of letters, digits, '-' or '_'")
    entry = _stream_session(session_id, config.trigger_config, reset=bool(payload.get("reset")))
    with entry["lock"]:
        return _stream_chunk(config, payload, session_id, entry)


def _stream_chunk(config, payload, session_id, entry):
    from recognition.transformer.landmarks import observation_from_frame

    controller = entry["controller"]

    results: list[dict] = []
    last_analysis = controller.last_analysis
    last_hands = 0
    events = []
    discarded = 0
    last_message = ""
    for frame in frames_from_payload(payload.get("frames") or []):
        timestamp = float(frame.timestamp)
        previous = entry["last_timestamp"]
        if not np.isfinite(timestamp):
            raise ValueError("Frame timestamps must be finite.")
        if previous is not None and timestamp <= previous:
            discarded += 1
            continue
        entry["last_timestamp"] = timestamp

        observation = observation_from_frame(frame)
        last_hands = len(frame.hands)
        event = controller.add_observation(
            timestamp,
            observation.trigger_values,
            (observation.recognition_values, observation.recognition_mask),
            pose_visibility=frame.pose_visibility,
        )
        last_analysis = controller.last_analysis
        last_message = event.message or last_message
        if event.segment is not None:
            events.append({"segment": asdict(event.segment), "accepted": event.infer, "message": event.message})
            if not event.infer:
                entry["failures"] += 1
        if not event.infer:
            continue

        sequence = np.stack([values for values, _mask in event.features])
        if len(sequence) < 4:
            continue
        entry["segments"] += 1
        evidence = event.segment
        top = config.recognizer.predict(sequence, topk=5)
        # Auto-mode results only ever reached the browser, which made the one
        # thing worth studying -- why a segment closed, and how long it was --
        # impossible to review afterwards. One line per segment, same shape as
        # the CLI prints, so both sessions can be analysed the same way.
        print(
            f"[stream {session_id[:8]}] #{entry['segments']:<3} "
            f"{evidence.clip_start_sec:7.2f} - {evidence.clip_end_sec:7.2f} "
            f"({evidence.clip_end_sec - evidence.clip_start_sec:5.2f}s, "
            f"{len(sequence):3d} frames, {evidence.reason})  "
            + "  ".join(f"{text} {prob:.2f}" for _label, text, prob in top[:3])
            if evidence
            else f"[stream {session_id[:8]}] #{entry['segments']} (no evidence)",
            flush=True,
        )
        results.append(
            {
                "index": entry["segments"],
                "start": round(float(evidence.clip_start_sec), 2) if evidence else None,
                "end": round(float(evidence.clip_end_sec), 2) if evidence else None,
                "frames": int(len(sequence)),
                "reason": evidence.reason if evidence else "unknown",
                "top": [
                    {"label": label, "text": text, "prob": round(float(prob), 6)}
                    for label, text, prob in top
                ],
            }
        )

    if payload.get("eof"):
        last_message = controller.finalize_video_eof(frame_interval_sec=1 / 30).message
    rest_distance = None
    if last_analysis is not None:
        rest_distance = controller.engine._reference_distance(last_analysis)

    return {
        "ok": True,
        "session": session_id,
        "rest_distance": None if rest_distance is None else round(rest_distance, 4),
        "rest_threshold": config.trigger_config.reference_rest_distance_threshold,
        "hands_detected": last_hands,
        "state": controller.state,
        "calibrated": bool(controller.calibrated),
        "rest_signature_status": controller.engine.rest_signature_status(last_analysis),
        "reference_revision": int(controller.engine.reference_revision),
        "rearm_ready": bool(controller.engine._rearm_ready),
        "buffered": int(controller.buffered_observations),
        "results": results,
        "events": events,
        "failure_count": entry["failures"],
        "discarded_frames": discarded,
        "last_message": last_message,
        "motion_score": None if last_analysis is None else last_analysis.effective_motion_score,
        "knees_visible": bool(last_analysis and last_analysis.knee_landmarks_valid),
        **controller.engine.calibration_diagnostics(last_analysis),
        "rest_candidate": bool(last_analysis and controller.engine._is_rest_candidate(last_analysis)),
    }


# ── multipart: stream the upload to disk instead of buffering it ─────────────


def _boundary_of(content_type: str) -> bytes:
    for part in content_type.split(";"):
        key, _, value = part.strip().partition("=")
        if key.lower() == "boundary":
            return value.strip('"').encode("ascii")
    raise ValueError("multipart upload has no boundary")


def read_multipart_file(
    rfile, length: int, content_type: str, destination, part_headers: list[str] | None = None
) -> str:
    """Copy the first file part of a multipart body to ``destination``.

    Written by hand rather than with ``cgi.FieldStorage``, which was removed in
    Python 3.13, and streamed rather than buffered so a 200 MB upload does not
    become 200 MB of resident memory.  Returns the client-supplied filename;
    the file part's own headers are appended to ``part_headers`` when given.
    """
    boundary = b"--" + _boundary_of(content_type)
    remaining = length
    filename = ""

    def read_line() -> bytes:
        nonlocal remaining
        line = rfile.readline(8192)
        remaining -= len(line)
        return line

    while remaining > 0:
        line = read_line()
        if not line:
            raise ValueError("upload ended before any file part")
        if not line.startswith(boundary):
            continue
        headers: list[str] = []
        while remaining > 0:
            header = read_line().decode("utf-8", "replace").strip()
            if not header:
                break
            headers.append(header)
        disposition = next(
            (h for h in headers if h.lower().startswith("content-disposition")), ""
        )
        if "filename=" not in disposition:
            continue
        filename = disposition.split("filename=", 1)[1].strip().strip('"')
        if part_headers is not None:
            part_headers.extend(headers)
        break

    if not filename:
        raise ValueError("no file field in the upload")

    terminator = b"\r\n" + boundary
    window = b""
    while remaining > 0:
        chunk = rfile.read(min(1024 * 1024, remaining))
        if not chunk:
            break
        remaining -= len(chunk)
        window += chunk
        cut = window.find(terminator)
        if cut >= 0:
            destination.write(window[:cut])
            return filename
        keep = len(terminator)
        if len(window) > keep:
            destination.write(window[:-keep])
            window = window[-keep:]
    destination.write(window.split(terminator)[0])
    return filename


#: Part Content-Types a browser plausibly sends for a video; anything else
#: (text/html, image/*, application/x-msdownload ...) is refused outright.
_ACCEPTED_PART_TYPES = ("video/", "application/octet-stream")
_QUICKTIME_ATOMS = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}


def looks_like_video(head: bytes, suffix: str) -> bool:
    """Check the container signature, since the extension and MIME are client claims."""
    if suffix in {".mp4", ".m4v", ".mov"}:
        return len(head) >= 8 and head[4:8] in _QUICKTIME_ATOMS
    if suffix in {".webm", ".mkv"}:
        return head.startswith(b"\x1a\x45\xdf\xa3")
    if suffix == ".avi":
        return head.startswith(b"RIFF") and head[8:12] == b"AVI "
    return False


def _part_type(part_headers: list[str]) -> str:
    for header in part_headers:
        name, _, value = header.partition(":")
        if name.strip().lower() == "content-type":
            return value.split(";", 1)[0].strip().lower()
    return ""


# ── link mode: refuse anything that is not a public web address ─────────────


def validate_fetch_url(url: str) -> None:
    """Allow only http(s) URLs whose host resolves solely to public addresses.

    This stops the link mode from being pointed at loopback, the LAN or cloud
    metadata services. It is checked once, before yt-dlp runs, so redirects and
    DNS rebinding are not covered; the mode stays off unless --allow-url-fetch.
    """
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("url must start with http:// or https://")
    host = parts.hostname
    if not host:
        raise ValueError("url has no host")
    try:
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError) as exc:
        raise ValueError("url host cannot be resolved") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        if not address.is_global:
            raise ValueError("url must point to a public address")


# ── HTTP ─────────────────────────────────────────────────────────────────────

#: Inline <script> blocks are allowed by hash, so the CSP needs no 'unsafe-inline'.
_INLINE_SCRIPT = re.compile(rb"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S)


def _browser_newlines(text: bytes) -> bytes:
    """HTML parsers turn CRLF and lone CR into LF before hashing a script."""
    return text.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def content_security_policy(html: bytes) -> str:
    hashes = " ".join(
        "'sha256-"
        + base64.b64encode(hashlib.sha256(_browser_newlines(block)).digest()).decode()
        + "'"
        for block in _INLINE_SCRIPT.findall(html)
    )
    return "; ".join(
        [
            "default-src 'self'",
            f"script-src 'self' {hashes} 'wasm-unsafe-eval'".replace("  ", " "),
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data: blob:",
            "media-src 'self' blob:",
            "connect-src 'self'",
            "worker-src 'self' blob:",
            "object-src 'none'",
            "base-uri 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


class Handler(BaseHTTPRequestHandler):
    server_version = "Knee42Webservice"
    timeout = REQUEST_TIMEOUT_SECONDS
    config: ServiceConfig

    def version_string(self) -> str:
        return self.server_version  # no Python version in the Server header

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)

    def end_headers(self) -> None:
        # On every response, including the stdlib's own error pages.
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    # -- helpers ------------------------------------------------------------

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _content_length(self, limit: int) -> int:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length <= 0:
            raise ValueError("payload is empty")
        if length > limit:
            raise HttpError(413, f"payload is larger than {limit} bytes")
        return length

    def _cross_site(self) -> bool:
        """True when a browser says this POST comes from another site.

        The service sends no CORS headers, so other sites cannot read replies,
        but a form or a text/plain fetch would still be *processed*. Requests
        without an Origin (curl, the team's server-side proxy) are unaffected.
        """
        origin = self.headers.get("Origin")
        if origin is None:
            return False
        host = (self.headers.get("Host") or "").strip().lower()
        return urlsplit(origin).netloc.lower() != host or not host

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._json({"ok": False, "message": f"not found: {path.name}"}, 404)
            return
        suffix = path.suffix.lower()
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".mjs": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".wasm": "application/wasm",
            ".task": "application/octet-stream",
        }.get(suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if suffix == ".html":
            self.send_header("Content-Security-Policy", content_security_policy(body))
        self.end_headers()
        self.wfile.write(body)

    def _safe(self, root: Path, relative: str) -> Path | None:
        """Resolve inside ``root`` only; anything escaping it returns None."""
        root = root.resolve()
        try:
            candidate = (root / relative.lstrip("/")).resolve()
        except (OSError, ValueError):
            return None
        return candidate if root in candidate.parents or candidate == root else None

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        route = self.path.split("?", 1)[0]
        if route in ("/", "/index.html"):
            self._file(STATIC / "index.html")
            return
        if route == "/health":
            self._json(
                {
                    "ok": True,
                    "model": self.config.recognizer.bundle.model_card.get("model_id"),
                    "classes": len(self.config.recognizer.labels),
                    "url_fetch": self.config.allow_url_fetch and bool(shutil.which("yt-dlp")),
                    "auto_trigger": True,
                    # index.html reads max_upload_mb and ytdlp; sending only the
                    # canonical names renders "undefined MB" in the banner.
                    "max_upload_bytes": MAX_UPLOAD_BYTES,
                    "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                    "ytdlp": self.config.allow_url_fetch and bool(shutil.which("yt-dlp")),
                    "max_video_seconds": MAX_VIDEO_SECONDS,
                }
            )
            return
        if route.startswith("/labels"):
            recognizer = self.config.recognizer
            self._json(
                {
                    "ok": True,
                    "labels": [
                        {"label": label, "text": recognizer.display_text(label)}
                        for label in recognizer.labels
                    ],
                }
            )
            return
        if route.startswith("/job/"):
            job = read_job(route[len("/job/") :])
            self._json(job or {"ok": False, "message": "unknown job"}, 200 if job else 404)
            return
        if route.startswith("/vendor/mediapipe/"):
            path = self._safe(self.config.vendor_dir, route[len("/vendor/mediapipe/") :])
            self._file(path) if path else self._json({"ok": False, "message": "bad path"}, 400)
            return
        path = self._safe(STATIC, route)
        self._file(path) if path else self._json({"ok": False, "message": "bad path"}, 400)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        route = self.path.split("?", 1)[0]
        try:
            if self._cross_site():
                raise HttpError(403, "cross-site requests are not accepted")
            if route == "/predict":
                self._handle_predict()
            elif route == "/stream":
                self._handle_stream()
            elif route == "/analyze_upload":
                self._handle_upload()
            elif route == "/analyze_url":
                self._handle_url()
            else:
                self._json({"ok": False, "message": f"no such route: {route}"}, 404)
        except HttpError as exc:
            self.close_connection = True  # the body may be unread
            self._json({"ok": False, "message": str(exc)}, exc.status)
        except ValueError as exc:
            self._json({"ok": False, "message": str(exc)}, 400)
        except (TimeoutError, ConnectionError):
            self.close_connection = True  # stalled or vanished client; nobody to answer
        except Exception:  # noqa: BLE001 - never leak internals to the page
            print(f"[error] {route}:\n{traceback.format_exc()}", flush=True)
            self._json({"ok": False, "message": "internal server error"}, 500)

    def _handle_predict(self) -> None:
        payload = load_json_object(self.rfile.read(self._content_length(MAX_JSON_BYTES)))
        result = predict_payload(self.config, payload)
        result["ok"] = True
        self._json(result)

    def _handle_stream(self) -> None:
        payload = load_json_object(self.rfile.read(self._content_length(MAX_JSON_BYTES)))
        self._json(stream_payload(self.config, payload))

    def _handle_upload(self) -> None:
        length = self._content_length(MAX_UPLOAD_BYTES)
        handle, temp_name = tempfile.mkstemp()
        temp_path = Path(temp_name)
        queued = False
        try:
            part_headers: list[str] = []
            with os.fdopen(handle, "wb") as target:
                filename = read_multipart_file(
                    self.rfile, length, self.headers.get("Content-Type", ""), target, part_headers
                )
            suffix = Path(filename).suffix.lower()
            if suffix not in VIDEO_SUFFIXES:
                raise ValueError(f"unsupported video type: {suffix or '(none)'}")
            part_type = _part_type(part_headers)
            if part_type and not part_type.startswith(_ACCEPTED_PART_TYPES):
                raise ValueError("the uploaded part is not declared as a video")
            with temp_path.open("rb") as handle_in:
                head = handle_in.read(16)
            if not looks_like_video(head, suffix):
                raise ValueError(f"file content is not a {suffix} video")
            job_id = create_job(Path(filename).name)
            enqueue(job_id, temp_path)
            queued = True
        finally:
            if not queued:
                temp_path.unlink(missing_ok=True)
        self._json({"ok": True, "job_id": job_id})

    def _handle_url(self) -> None:
        if not self.config.allow_url_fetch:
            raise ValueError("URL fetching is disabled; start the server with --allow-url-fetch")
        if not shutil.which("yt-dlp"):
            raise ValueError("yt-dlp is not installed")
        length = self._content_length(MAX_URL_JSON_BYTES)
        payload = load_json_object(self.rfile.read(length))
        url = str(payload.get("url", "")).strip()
        validate_fetch_url(url)

        job_id = create_job(url)
        target_dir = Path(tempfile.mkdtemp())
        update_job(job_id, state="running", phase="downloading")
        try:
            subprocess.run(
                [
                    "yt-dlp",
                    "--ignore-config",
                    "--no-playlist",
                    "--max-filesize", str(MAX_UPLOAD_BYTES),
                    "-o", str(target_dir / "video.%(ext)s"),
                    "--",
                    url,
                ],
                check=True,
                capture_output=True,
                timeout=DOWNLOAD_TIMEOUT,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            print(f"[url {job_id[:8]}] download failed: {exc}", flush=True)
            raise ValueError("download failed") from exc
        downloaded = next((p for p in target_dir.iterdir() if p.is_file()), None)
        if downloaded is None:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise ValueError("download produced no file")
        enqueue(job_id, downloaded, cleanup_dir=target_dir)
        self._json({"ok": True, "job_id": job_id})


# ── TLS ──────────────────────────────────────────────────────────────────────


def ensure_certificate(cert_dir: Path) -> tuple[Path, Path]:
    """Return an existing certificate pair, generating a self-signed one if needed."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    certfile, keyfile = cert_dir / "server.crt", cert_dir / "server.key"
    if certfile.is_file() and keyfile.is_file():
        return certfile, keyfile
    if not shutil.which("openssl"):
        raise SystemExit(
            "no certificate found and openssl is unavailable; "
            "pass --certfile and --keyfile explicitly"
        )
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
            "-subj", "/CN=localhost",
            "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
            "-keyout", str(keyfile), "-out", str(certfile),
        ],
        check=True,
        capture_output=True,
    )
    return certfile, keyfile


def validate_plain_http_host(host: str) -> None:
    """Refuse unencrypted HTTP unless it is confined to this computer."""
    if host.strip().lower() not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("--http is allowed only with a loopback host")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8642)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--hand-model", type=Path, default=None)
    parser.add_argument("--pose-model", type=Path, default=None)
    parser.add_argument(
        "--vendor-dir",
        type=Path,
        default=None,
        help="directory served at /vendor/mediapipe/ (MediaPipe web assets and .task files)",
    )
    parser.add_argument(
        "--trigger-config",
        type=Path,
        default=DEFAULT_TRIGGER_CONFIG,
        help="auto-trigger thresholds used by the camera's automatic mode",
    )
    parser.add_argument(
        "--expected-manifest-sha256",
        default=None,
        help="refuse to start unless the bundle's integrity_manifest.sha256 has this "
        "SHA-256 (also read from SLR_EXPECTED_MANIFEST_SHA256)",
    )
    parser.add_argument("--certfile", type=Path, default=None)
    parser.add_argument("--keyfile", type=Path, default=None)
    parser.add_argument(
        "--http",
        action="store_true",
        help="serve plain HTTP for local loopback testing only",
    )
    parser.add_argument(
        "--allow-url-fetch",
        action="store_true",
        help="enable the paste-a-link mode, which shells out to yt-dlp",
    )
    args = parser.parse_args(argv)

    config = ServiceConfig(args)
    Handler.config = config

    certfile: Path | None = None
    keyfile: Path | None = None
    if args.http:
        validate_plain_http_host(args.host)
    elif args.certfile and args.keyfile:
        certfile, keyfile = args.certfile, args.keyfile
    else:
        certfile, keyfile = ensure_certificate(HERE / "certs")

    threading.Thread(target=worker_loop, args=(config,), daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    if not args.http:
        assert certfile is not None and keyfile is not None
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)

    card = config.recognizer.bundle.model_card
    print(f"[init] model  {card.get('model_id')} ({len(config.recognizer.labels)} classes)")
    print(f"[init] bundle {config.bundle_dir}")
    print(f"[init] vendor {config.vendor_dir}")
    scheme = "http" if args.http else "https"
    tls_note = "local loopback only" if args.http else f"TLS: {certfile.name}"
    print(f"[init] listening on {scheme}://{args.host}:{args.port}  ({tls_note})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[exit] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
