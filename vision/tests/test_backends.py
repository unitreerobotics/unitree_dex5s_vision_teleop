"""Unit tests for pluggable 3D hand-pose backends (HaMeR & MediaPipe)."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backends import (
    HaMeRBackend,
    HandDetection,
    MediaPipeHandBackend,
    create_backend,
    normalize_wrist_relative,
    select_nearest_detections,
)


class BackendHelperTests(unittest.TestCase):
    def test_normalize_wrist_relative(self):
        pts = np.ones((21, 3), dtype=np.float32) * np.array([1.0, 2.0, 3.0], dtype=np.float32)
        pts[4] = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        rel, wrist = normalize_wrist_relative(pts)
        np.testing.assert_allclose(wrist, [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(rel[0], [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(rel[4], [0.1, 0.2, 0.3], atol=1e-6)

    def test_select_nearest_detections_single_hand_and_multi_hand(self):
        base = np.zeros((21, 3), dtype=np.float32)
        dets = [
            HandDetection(base, is_right=True, confidence=0.9, translation=np.array([0, 0, 1.2], dtype=np.float32)),
            HandDetection(base, is_right=True, confidence=0.7, translation=np.array([0, 0, 0.5], dtype=np.float32)),
            HandDetection(base, is_right=False, confidence=0.8, translation=np.array([0, 0, 0.8], dtype=np.float32)),
            HandDetection(base, is_right=False, confidence=0.2, translation=np.array([0, 0, 0.1], dtype=np.float32)),
        ]
        # Default single_hand=True returns only the single closest hand across all sides.
        one = select_nearest_detections(dets, min_confidence=0.5)
        self.assertEqual(len(one), 1)
        self.assertTrue(one[0].is_right)
        self.assertAlmostEqual(float(one[0].translation[2]), 0.5)

        # single_hand=False keeps closest per side.
        both = select_nearest_detections(dets, min_confidence=0.5, single_hand=False)
        self.assertEqual(len(both), 2)
        by_side = {d.is_right: d for d in both}
        self.assertAlmostEqual(float(by_side[True].translation[2]), 0.5)
        self.assertAlmostEqual(float(by_side[False].translation[2]), 0.8)

        # target_hand filters by side.
        left_only = select_nearest_detections(dets, min_confidence=0.5, target_hand="left")
        self.assertEqual(len(left_only), 1)
        self.assertFalse(left_only[0].is_right)
        self.assertAlmostEqual(float(left_only[0].translation[2]), 0.8)

    def test_factory_creates_mediapipe_and_hamer(self):
        self.assertIsInstance(create_backend("mediapipe"), MediaPipeHandBackend)
        self.assertIsInstance(create_backend("hamer"), HaMeRBackend)
        with self.assertRaises(ValueError):
            create_backend("unknown_backend")


class MediaPipeAdapterTests(unittest.TestCase):
    def test_unmirrored_camera_side_and_stream_coordinates(self):
        from backends.hamer_backend import _MediaPipe2DBoxDetector

        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        landmarks = SimpleNamespace(landmark=[
            SimpleNamespace(x=i / 100, y=i / 200, z=0.) for i in range(21)
        ])
        hands = MagicMock()
        backend = MediaPipeHandBackend()
        detector = _MediaPipe2DBoxDetector()
        backend._hands = detector._hands = hands
        for label, side in (("Left", "right"), ("Right", "left")):
            with self.subTest(label=label):
                result = SimpleNamespace(classification=[SimpleNamespace(label=label, score=.98)])
                hands.process.return_value = SimpleNamespace(
                    multi_hand_world_landmarks=[landmarks],
                    multi_hand_landmarks=[landmarks],
                    multi_handedness=[result],
                )
                detections = backend.infer(frame, .5)
                selected = select_nearest_detections(detections, .5, target_hand=side)
                self.assertEqual(len(selected), 1)
                self.assertFalse(select_nearest_detections(detections, .5, target_hand=label.lower()))
                self.assertEqual(detector.detect(frame, .5)[0][1], side)
                det = selected[0]
                np.testing.assert_allclose(det.keypoints_2d[10], [20, 5])
                self.assertAlmostEqual(det.joints_3d[10, 0], .1 if side == "right" else -.1)


class HaMeRAdapterTests(unittest.TestCase):
    def test_left_hand_reflected_once_between_hamer_and_showcase(self):
        from queue import Queue
        from showcase_stream import ShowcaseStreamer

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        joints = np.zeros((21, 3), dtype=np.float32)
        joints[0] = [0.01, 0.02, 0.03]
        joints[8] = [0.04, -0.10, -0.01]
        # Keep the real frame conversion but skip the HTTP worker.
        stream = ShowcaseStreamer.__new__(ShowcaseStreamer)
        stream.pending = Queue()
        for side, sign in (("left", -1), ("right", 1)):
            with self.subTest(side=side):
                backend = HaMeRBackend(device="cpu", target_hand=side)
                backend._device = "cpu"
                backend._detector = MagicMock()
                backend._detector.detect.return_value = [(np.array([100, 60, 220, 180]), side, .95)]
                backend._trt = MagicMock()
                backend._trt.infer_crop.return_value = {
                    "pred_keypoints_3d": joints[None],
                    "pred_cam": np.array([[1., 0., 0.]], dtype=np.float32),
                }
                det, = backend.infer(frame, .3)
                self.assertGreater(sign * (det.keypoints_2d[8, 0] - 160), 0)
                stream.send_frame(frame, [(det.joints_3d, det.side_float, det.confidence)], 1)
                hand, = stream.pending.get_nowait()[1]
                self.assertEqual(hand["side"], side)
                np.testing.assert_allclose(hand["points"], (joints - joints[0]) * [sign, 1, 1])


    def test_hamer_infer_with_trt_runner_rescues_near_flip_and_ignores_distant_opposite_hand(self):
        backend = HaMeRBackend(device="cpu", fp16=False, single_hand=True, target_hand="right")
        fake_detector = MagicMock()
        kp3d = np.zeros((1, 21, 3), dtype=np.float32)
        kp3d[0, 8] = np.array([0.02, -0.10, 0.01], dtype=np.float32)
        fake_trt = MagicMock()
        fake_trt.infer_crop.return_value = {
            "pred_keypoints_3d": kp3d,
            "pred_cam": np.array([[10.0, 0.0, 0.0]], dtype=np.float32),
        }
        backend._device = "cpu"
        backend._detector = fake_detector
        backend._trt = fake_trt
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Only opposite hand visible initially -> should NOT lock onto it.
        fake_detector.detect.return_value = [
            (np.array([20.0, 100.0, 180.0, 260.0], dtype=np.float32), "left", 0.90),
        ]
        self.assertEqual(backend.infer(frame, confidence_threshold=0.3), [])

        # 2. Both hands visible -> picks target right hand.
        fake_detector.detect.return_value = [
            (np.array([20.0, 100.0, 180.0, 260.0], dtype=np.float32), "left", 0.90),
            (np.array([320.0, 100.0, 500.0, 280.0], dtype=np.float32), "right", 0.85),
        ]
        dets = backend.infer(frame, confidence_threshold=0.3)
        self.assertEqual(len(dets), 1)
        self.assertTrue(dets[0].is_right)

        # 3. Right hand momentarily flips label to "left" at the SAME position -> rescued!
        fake_detector.detect.return_value = [
            (np.array([20.0, 100.0, 180.0, 260.0], dtype=np.float32), "left", 0.92),
            (np.array([325.0, 102.0, 505.0, 282.0], dtype=np.float32), "left", 0.80),
        ]
        dets = backend.infer(frame, confidence_threshold=0.3)
        self.assertEqual(len(dets), 1)
        self.assertTrue(dets[0].is_right)
        self.assertEqual(dets[0].joints_3d.shape, (21, 3))
        self.assertEqual(dets[0].keypoints_2d.shape, (21, 2))
        self.assertGreater(float(dets[0].translation[2]), 0.0)

        # 4. Right hand leaves frame, only distant left hand remains -> returns empty (does NOT jump!).
        fake_detector.detect.return_value = [
            (np.array([20.0, 100.0, 180.0, 260.0], dtype=np.float32), "left", 0.92),
        ]
        self.assertEqual(backend.infer(frame, confidence_threshold=0.3), [])


if __name__ == "__main__":
    unittest.main()
