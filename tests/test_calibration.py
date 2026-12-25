"""Unit tests for Dex5-S hand & pinch calibration fitting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_fit as cf  # noqa: E402


def _make_synthetic_open_hand(scale: float = 1.0) -> np.ndarray:
    """Create a synthetic 21x3 open hand with known finger segment lengths."""
    pts = np.zeros((21, 3), dtype=np.float64)
    for fi, (_, (w, mcp, pip, dip, tip)) in enumerate(cf.FINGER_CHAINS.items()):
        x = (fi - 2) * 0.02
        pts[mcp] = [x, 0.08 * scale, 0.0]
        pts[pip] = [x, 0.12 * scale, 0.0]
        pts[dip] = [x, 0.15 * scale, 0.0]
        pts[tip] = [x, 0.175 * scale, 0.0]
    return pts


def _make_synthetic_pinch(tip_idx: int, gap_m: float) -> np.ndarray:
    pts = _make_synthetic_open_hand()
    pts[4] = np.array([0.0, 0.12, 0.05], dtype=np.float64)
    pts[tip_idx] = pts[4] + np.array([gap_m, 0.0, 0.0], dtype=np.float64)
    return pts


class CalibrationFitTests(unittest.TestCase):
    def test_fit_calibration_computes_segment_scaling_and_pinch_thresholds(self):
        open_frames = np.stack([_make_synthetic_open_hand(1.0) for _ in range(10)], axis=0)
        pinches = {
            "index": np.stack([_make_synthetic_pinch(8, 0.018) for _ in range(10)], axis=0),
            "middle": np.stack([_make_synthetic_pinch(12, 0.020) for _ in range(10)], axis=0),
            "ring": np.stack([_make_synthetic_pinch(16, 0.022) for _ in range(10)], axis=0),
            "pinky": np.stack([_make_synthetic_pinch(20, 0.025) for _ in range(10)], axis=0),
        }
        capture = {"open_hand": open_frames.tolist(), "pinches": {k: v.tolist() for k, v in pinches.items()}}
        robot_segs = {
            f: np.array([0.09, 0.045, 0.032, 0.028], dtype=np.float64)
            for f in cf.FINGER_NAMES
        }
        seg_scaling, pinch_scaling, thresholds, measured_cm = cf.fit_calibration(
            capture, robot_segs, robot_index_reach=0.19
        )
        self.assertEqual(set(seg_scaling.keys()), set(cf.FINGER_NAMES))
        for vals in seg_scaling.values():
            self.assertEqual(len(vals), 4)
            for v in vals:
                self.assertTrue(0.4 <= v <= 2.5)
        self.assertTrue(0.5 <= pinch_scaling <= 2.0)
        self.assertAlmostEqual(measured_cm["index"], 1.8, places=2)
        self.assertAlmostEqual(measured_cm["pinky"], 2.5, places=2)
        for finger in cf.NON_THUMB_FINGERS:
            self.assertGreater(thresholds[finger]["d1"], measured_cm[finger])
            self.assertGreater(thresholds[finger]["d2"], thresholds[finger]["d1"])

    def test_write_retarget_yaml_preserves_structure_and_creates_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "retarget.yaml"
            dst.write_text((ROOT / "config/retarget.yaml").read_text())
            seg = {f: [1.0, 1.1, 1.2, 1.3] for f in cf.FINGER_NAMES}
            pt = {f: {"d1": 2.1, "d2": 3.8} for f in cf.NON_THUMB_FINGERS}
            bak = cf.write_retarget_yaml(dst, dst, seg, 1.05, pt, backup=True)
            self.assertIsNotNone(bak)
            self.assertTrue(bak.is_file())
            loaded = yaml.safe_load(dst.read_text())
            self.assertAlmostEqual(loaded["retarget"]["pinch_scaling"], 1.05)
            self.assertEqual(loaded["retarget"]["segment_scaling"]["index"], [1.0, 1.1, 1.2, 1.3])
            self.assertEqual(loaded["retarget"]["pinch_thresholds"]["index"], {"d1": 2.1, "d2": 3.8})

    def test_robot_segment_lengths_load_from_dex5s_urdf(self):
        robot_segs, reach = cf.get_robot_segment_lengths(ROOT / "config/retarget.yaml", hand="right")
        self.assertEqual(set(robot_segs.keys()), set(cf.FINGER_NAMES))
        for fname, segs in robot_segs.items():
            self.assertEqual(segs.shape, (4,))
            self.assertTrue((segs > 0.005).all(), f"{fname} segments too small: {segs}")
        self.assertTrue(0.10 < reach < 0.30)


class WebCalibrationSessionTests(unittest.TestCase):
    def test_full_web_calibration_lifecycle_and_hot_reload_flag(self):
        from retarget import Retargeter
        from showcase.calibration_session import CalibrationSession, STEPS

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "retarget.yaml"
            cfg.write_text((ROOT / "config/retarget.yaml").read_text())
            retargeter = Retargeter.from_yaml(str(cfg), hand_side="right")
            session = CalibrationSession(cfg, "right", retargeter)

            self.assertEqual(session.read()["status"], "idle")
            st = session.action("start")
            self.assertEqual(st["status"], "ready")
            self.assertEqual(st["step"]["key"], "open_hand")

            # Step 1: capture open_hand frames
            session.action("capture")
            open_pts = _make_synthetic_open_hand(1.0)
            for _ in range(STEPS[0]["target"]):
                session.observe(open_pts)
            st = session.read()
            self.assertEqual(st["status"], "ready")
            self.assertEqual(st["step"]["key"], "index")

            # Step 2: capture index pinch
            session.action("capture")
            idx_pinch = _make_synthetic_pinch(8, 0.017)
            for _ in range(STEPS[1]["target"]):
                session.observe(idx_pinch)
            self.assertEqual(session.read()["step"]["key"], "middle")

            # Steps 3-5: skip remaining pinches -> reaches review
            session.action("skip")
            session.action("skip")
            st = session.action("skip")
            self.assertEqual(st["status"], "review")
            self.assertIn("index", st["result"]["pinch_thresholds"])
            self.assertAlmostEqual(st["result"]["measured_cm"]["index"], 1.7, places=2)

            # Apply saves YAML with backup and sets hot-reload flag
            st = session.action("apply")
            self.assertEqual(st["status"], "applied")
            self.assertTrue(session.consume_reload_request())
            self.assertFalse(session.consume_reload_request())
            loaded = yaml.safe_load(cfg.read_text())
            self.assertEqual(
                loaded["retarget"]["pinch_thresholds"]["index"],
                st["result"]["pinch_thresholds"]["index"],
            )


if __name__ == "__main__":
    unittest.main()
