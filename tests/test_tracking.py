"""Tests for Pop animations and DabTrackerSession frame processing."""
import itertools
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import tracking  # noqa: E402
from tests.test_dabs import ARMS_DOWN, LEFT_DAB, SWIPE_LEFT, motion, pose  # noqa: E402


class PopTests(unittest.TestCase):
    def test_each_huss_looks_different_and_avoids_the_others(self):
        rng, pops = random.Random(1), []
        for i in range(4):
            pops.append(tracking.make_pop(i, (900, 250), 1280, 720, i * 0.1, pops, rng))
        colors = [p.color for p in pops]
        self.assertTrue(all(a != b for a, b in zip(colors, colors[1:])))
        self.assertEqual(len({p.angle for p in pops}), 4)
        for a, b in itertools.combinations(pops, 2):
            self.assertGreater(np.hypot(a.x - b.x, a.y - b.y), 60)

    def test_huss_is_drawn_then_expires(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        pop = tracking.Pop(640, 300, 10, 2.0, tracking.GOLD, born=0.0)
        self.assertTrue(tracking.draw_pop(frame, pop, 0.3))
        self.assertGreater(frame.sum(), 0)
        blank = np.zeros_like(frame)
        self.assertFalse(tracking.draw_pop(blank, pop, tracking.POP_LIFE + 0.01))
        self.assertEqual(blank.sum(), 0)

    def test_huss_at_the_screen_edge_does_not_crash(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for x, y in ((0, 0), (1280, 720), (-500, 300)):
            tracking.draw_pop(frame, tracking.Pop(x, y, 15, 2.6, tracking.MINT, born=0.0), 0.05)


class SessionTests(unittest.TestCase):
    def landmarks(self, points):
        return [SimpleNamespace(x=x / 1280, y=y / 720, z=0.0, visibility=0.99) for x, y in points]

    def run_sequence(self, start, end):
        frames = [p * [1, 0.6] for _, p in motion(pose(start), pose(end), 0.2, hold=0.4)]
        results = [SimpleNamespace(pose_landmarks=[self.landmarks(p)]) for p in frames]
        landmarker = SimpleNamespace(detect_for_video=lambda _img, _ts, it=iter(results): next(it))
        session = tracking.DabTrackerSession(debug=True)
        image = np.zeros((720, 1280, 3), np.uint8)

        updates = []
        with patch.dict(sys.modules, {
            "mediapipe": SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1)),
        }):
            for idx in range(len(results)):
                updates.append(session.process_frame(image, landmarker, now=idx / 60))
        return updates

    def test_session_counts_full_dab_and_emits_sound_index(self):
        updates = self.run_sequence(ARMS_DOWN, LEFT_DAB)
        events = [u for u in updates if u.event and u.event.kind != "slow"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event.kind, "dab")
        self.assertEqual(events[0].sound_index, 0)
        self.assertEqual(updates[-1].dabs, 1)
        self.assertEqual(updates[-1].halves, 0)
        self.assertEqual(updates[-1].rgb_frame.shape, (720, 1280, 3))

    def test_session_counts_half_dab(self):
        updates = self.run_sequence(ARMS_DOWN, SWIPE_LEFT)
        events = [u for u in updates if u.event and u.event.kind == "half"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event.side, "Left")
        self.assertEqual(events[0].sound_index, 0)
        self.assertEqual(updates[-1].halves, 1)

    def test_webrtc_processor_tracks_dabs_and_drains_sounds(self):
        frames = [p * [1, 0.6] for _, p in motion(pose(ARMS_DOWN), pose(LEFT_DAB), 0.2, hold=0.4)]
        results = [SimpleNamespace(pose_landmarks=[self.landmarks(p)]) for p in frames]
        closed = []
        landmarker = SimpleNamespace(
            detect_for_video=lambda _img, _ts, it=iter(results): next(it),
            close=lambda: closed.append(True),
        )
        processor = tracking.WebRtcDabProcessor(b"model")
        processor.configure(3.0, 2.0, True)
        image = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(tracking, "create_landmarker", return_value=landmarker), \
             patch.dict(sys.modules, {
                 "mediapipe": SimpleNamespace(Image=lambda **kw: kw, ImageFormat=SimpleNamespace(SRGB=1)),
             }):
            for idx in range(len(results)):
                out = processor.process_bgr(image, now=idx / 60)
                self.assertEqual(out.shape, (720, 1280, 3))

        snap = processor.snapshot()
        self.assertEqual(snap["dabs"], 1)
        self.assertEqual(snap["sounds"], [0])
        self.assertEqual(processor.snapshot()["sounds"], [])
        processor.reset()
        self.assertEqual(processor.snapshot()["dabs"], 0)
        processor.close()
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
