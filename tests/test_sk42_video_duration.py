"""SK-03: The 180-second cap must stop tracking, not trim afterwards.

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


class VideoDurationTests(unittest.TestCase):
    """The 180 s cap must stop tracking, not just trim afterwards."""

    def test_tracking_stops_at_the_duration_cap(self):
        import cv2
        import numpy as np

        from recognition.transformer.landmarks import MediaPipeLandmarkExtractor, TrackedFrame

        tmp = Path(tempfile.mkdtemp(prefix="sk42-video-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        path = tmp / "long.avi"
        fps, seconds = 2.0, 30
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 32))
        for _ in range(int(fps * seconds)):
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
        writer.release()

        extractor = MediaPipeLandmarkExtractor.__new__(MediaPipeLandmarkExtractor)
        extractor.selfie_flip = False
        extractor.resize_width = 0
        calls = []

        def fake_track(rgb, index, timestamp):
            calls.append(timestamp)
            return TrackedFrame(index=index, timestamp=timestamp, pose=None, hands={})

        extractor._track = fake_track
        frames = extractor.run_video(path, max_seconds=10.0)
        self.assertLessEqual(max(calls), 10.0)
        self.assertLessEqual(len(calls), int(10.0 * fps) + 1)
        self.assertEqual(len(frames), len(calls))

    def test_analyze_video_passes_the_cap_to_the_tracker(self):
        from recognition.transformer import segmentation

        seen = {}

        class FakeExtractor:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def run_video(self, path, *, progress=None, max_seconds=0.0):
                seen["max_seconds"] = max_seconds
                return []

        with mock.patch.object(segmentation, "MediaPipeLandmarkExtractor", FakeExtractor):
            with self.assertRaises(ValueError):
                segmentation.analyze_video(
                    "x.mp4", None, hand_model="h", pose_model="p", max_seconds=180.0
                )
        self.assertEqual(seen["max_seconds"], 180.0)


if __name__ == "__main__":
    unittest.main()
