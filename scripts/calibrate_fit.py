#!/usr/bin/env python3
"""Fit Dex5-S retarget.yaml parameters from a captured hand calibration JSON.

Computes:
  - `retarget.segment_scaling` (per-finger 4-segment ratios: wrist->MCP, MCP->PIP, PIP->DIP, DIP->TIP)
  - `retarget.pinch_scaling`   (wrist->index_tip anchor reach ratio)
  - `retarget.pinch_thresholds` (per-finger d1/d2 in cm derived from measured pinch tip distances)
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Tuple

import numpy as np
from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
NON_THUMB_FINGERS = ("index", "middle", "ring", "pinky")

# Canonical 21-keypoint chains: (wrist, MCP, PIP, DIP, TIP)
FINGER_CHAINS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "pinky": (0, 17, 18, 19, 20),
}
PINCH_TIP_INDEX = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}


def compute_human_segment_lengths(open_frames: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
    """Compute median 4-segment lengths (m) per finger and median wrist->index_tip reach (m)."""
    frames = np.asarray(open_frames, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[1:] != (21, 3) or len(frames) == 0:
        raise ValueError(f"Expected open_hand frames with shape (N, 21, 3), got {frames.shape}")

    seg_lengths: Dict[str, np.ndarray] = {}
    for name, (w, mcp, pip, dip, tip) in FINGER_CHAINS.items():
        d0 = np.linalg.norm(frames[:, mcp] - frames[:, w], axis=1)
        d1 = np.linalg.norm(frames[:, pip] - frames[:, mcp], axis=1)
        d2 = np.linalg.norm(frames[:, dip] - frames[:, pip], axis=1)
        d3 = np.linalg.norm(frames[:, tip] - frames[:, dip], axis=1)
        seg_lengths[name] = np.array(
            [np.median(d0), np.median(d1), np.median(d2), np.median(d3)],
            dtype=np.float64,
        )

    index_reach = float(np.median(np.linalg.norm(frames[:, 8] - frames[:, 0], axis=1)))
    return seg_lengths, index_reach


def compute_pinch_thresholds(
    pinch_frames_by_finger: Dict[str, np.ndarray],
    *,
    d1_margin_cm: float = 0.5,
    d2_min_gap_cm: float = 1.2,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Derive per-finger pinch activation thresholds (d1, d2 in cm) from measured pinch distances."""
    thresholds: Dict[str, Dict[str, float]] = {}
    measured_cm: Dict[str, float] = {}
    for finger in NON_THUMB_FINGERS:
        raw = pinch_frames_by_finger.get(finger)
        if raw is None or len(raw) == 0:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (21, 3):
            raise ValueError(f"Invalid pinch frames for {finger}: {arr.shape}")
        tip_idx = PINCH_TIP_INDEX[finger]
        dists_cm = np.linalg.norm(arr[:, 4] - arr[:, tip_idx], axis=1) * 100.0
        med_cm = float(np.median(dists_cm))
        p80_cm = float(np.percentile(dists_cm, 80))
        d1 = round(float(np.clip(max(med_cm + d1_margin_cm, p80_cm + 0.25), 0.8, 4.5)), 2)
        d2 = round(float(np.clip(max(d1 + d2_min_gap_cm, d1 * 1.85), d1 + 0.8, 7.5)), 2)
        thresholds[finger] = {"d1": d1, "d2": d2}
        measured_cm[finger] = med_cm
    return thresholds, measured_cm


def get_robot_segment_lengths(retarget_yaml: Path, hand: str) -> Tuple[Dict[str, np.ndarray], float]:
    """Compute Dex5-S robot 4-segment lengths (m) and wrist->index_tip reach (m) at neutral pose."""
    from retarget import Retargeter

    retargeter = Retargeter.from_yaml(str(retarget_yaml), hand_side=hand)
    return retargeter.measurements()


def fit_calibration(
    capture: dict,
    robot_segs: Dict[str, np.ndarray],
    robot_index_reach: float,
) -> Tuple[Dict[str, List[float]], float, Dict[str, Dict[str, float]], Dict[str, float]]:
    """Compute segment_scaling, pinch_scaling, and pinch_thresholds from capture + robot FK."""
    human_segs, human_index_reach = compute_human_segment_lengths(np.asarray(capture["open_hand"]))

    segment_scaling: Dict[str, List[float]] = {}
    for fname in FINGER_NAMES:
        h = np.maximum(human_segs[fname], 1e-4)
        r = robot_segs[fname]
        ratios = np.clip(r / h, 0.4, 2.5)
        segment_scaling[fname] = [round(float(x), 3) for x in ratios]

    pinch_scaling = round(float(np.clip(robot_index_reach / max(human_index_reach, 1e-4), 0.5, 2.0)), 4)
    thresholds, measured_cm = compute_pinch_thresholds(capture.get("pinches", {}))
    return segment_scaling, pinch_scaling, thresholds, measured_cm


def write_retarget_yaml(
    src_yaml: Path,
    dst_yaml: Path,
    segment_scaling: Dict[str, List[float]],
    pinch_scaling: float,
    pinch_thresholds: Dict[str, Dict[str, float]],
    *,
    backup: bool = True,
) -> Path | None:
    """Update retarget YAML in-place (with timestamped backup) or write to a new file."""
    backup_path = None
    if backup and dst_yaml.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_path = dst_yaml.with_name(f"{dst_yaml.name}.bak-{stamp}")
        shutil.copy2(dst_yaml, backup_path)

    ryaml = YAML()
    ryaml.preserve_quotes = True
    with open(src_yaml) as f:
        doc = ryaml.load(f)

    rt = doc.setdefault("retarget", {})
    rt["pinch_scaling"] = float(pinch_scaling)
    seg_section = rt.setdefault("segment_scaling", {})
    for fname, vals in segment_scaling.items():
        seg_section[fname] = list(vals)

    if pinch_thresholds:
        pt_section = rt.setdefault("pinch_thresholds", {})
        for fname, vals in pinch_thresholds.items():
            pt_section[fname] = {"d1": float(vals["d1"]), "d2": float(vals["d2"])}

    dst_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_yaml, "w") as f:
        ryaml.dump(doc, f)
    return backup_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit retarget.yaml from calibration capture JSON")
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--retarget-config", type=Path, default=ROOT / "config/retarget.yaml")
    p.add_argument("--output", type=Path, default=None, help="Output YAML path (defaults to --retarget-config)")
    p.add_argument("--dry-run", action="store_true", help="Print calibrated values without modifying YAML")
    args = p.parse_args(argv)

    capture = json.loads(args.capture.read_text())
    hand = capture.get("hand", "right")
    robot_segs, robot_reach = get_robot_segment_lengths(args.retarget_config, hand=hand)
    seg_scaling, pinch_scaling, thresholds, measured_cm = fit_calibration(
        capture, robot_segs, robot_reach
    )

    print("\n================ 标定结果摘要 ================")
    print(f"后端: {capture.get('backend')} | 手侧: {hand} | 相机: {capture.get('camera')}")
    print(f"pinch_scaling: {pinch_scaling}")
    print("segment_scaling:")
    for fname in FINGER_NAMES:
        print(f"  {fname:6s}: {seg_scaling[fname]}")
    print("pinch_thresholds (cm):")
    for fname in NON_THUMB_FINGERS:
        if fname in thresholds:
            print(
                f"  {fname:6s}: 实测捏合={measured_cm[fname]:.2f} cm  ->  "
                f"d1={thresholds[fname]['d1']:.2f}, d2={thresholds[fname]['d2']:.2f}"
            )

    if args.dry_run:
        print("\n(--dry-run 模式，未写入配置文件)")
        return 0

    dst = args.output or args.retarget_config
    bak = write_retarget_yaml(args.retarget_config, dst, seg_scaling, pinch_scaling, thresholds)
    if bak is not None:
        print(f"\n原配置已备份至: {bak}")
    print(f"标定参数已写入: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
