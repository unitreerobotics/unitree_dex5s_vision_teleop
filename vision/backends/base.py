"""Common interface and keypoint conversion helpers for 3D hand-pose backends.

Canonical 21-keypoint order expected by the retargeter / HandEMA / ShowcaseStreamer:
    0: wrist
    1..4:   thumb  (CMC, MCP, IP, TIP)
    5..8:   index  (MCP, PIP, DIP, TIP)
    9..12:  middle (MCP, PIP, DIP, TIP)
    13..16: ring   (MCP, PIP, DIP, TIP)
    17..20: pinky  (MCP, PIP, DIP, TIP)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np


HAND21_JOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)

# Standard bone connections for 2D overlay drawing.
HAND21_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class HandDetection:
    """3D joints use canonical right-hand axes. Translation and 2D pixels use camera axes."""

    joints_3d: np.ndarray                 # (21, 3) float32 in meters (wrist-relative or camera frame)
    is_right: bool                        # True for right hand, False for left hand
    confidence: float                     # Detection confidence in [0, 1]
    translation: Optional[np.ndarray] = None   # (3,) float32 camera translation in meters
    keypoints_2d: Optional[np.ndarray] = None  # (21, 2) float32 pixel coordinates for overlay

    @property
    def side_float(self) -> float:
        return 1.0 if self.is_right else 0.0


def normalize_wrist_relative(joints_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split camera-space 3D joints into (wrist_relative_joints, wrist_translation)."""
    arr = np.asarray(joints_3d, dtype=np.float32)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) joints, got {arr.shape}")
    wrist = arr[0].copy()
    return arr - wrist[None, :], wrist


def select_nearest_detections(
    detections: Iterable[HandDetection],
    min_confidence: float,
    *,
    single_hand: bool = True,
    target_hand: Optional[str] = None,
) -> List[HandDetection]:
    """Select the nearest valid hand(s) by 3D camera distance (tie-break by confidence).

    Args:
        detections: Candidate hand detections.
        min_confidence: Minimum detection confidence threshold.
        single_hand: If True (default), return at most ONE nearest hand across the
            entire frame. If False, return at most one nearest hand per side.
        target_hand: Optional side filter ("left" or "right").
    """
    side_filter: Optional[bool] = None
    if target_hand in ("left", "right"):
        side_filter = target_hand == "right"

    candidates: List[tuple[tuple[float, float], HandDetection]] = []
    for det in detections:
        if side_filter is not None and det.is_right != side_filter:
            continue
        if not np.isfinite(det.confidence) or det.confidence < min_confidence:
            continue
        if det.joints_3d.shape != (21, 3) or not np.isfinite(det.joints_3d).all():
            continue
        if det.translation is not None and np.isfinite(det.translation).all() and det.translation[2] > 0:
            dist = float(np.linalg.norm(det.translation))
        else:
            dist = float("inf")
        rank = (dist, -float(det.confidence))
        candidates.append((rank, det))

    if not candidates:
        return []
    if single_hand:
        return [min(candidates, key=lambda item: item[0])[1]]

    chosen: dict[bool, tuple[tuple[float, float], HandDetection]] = {}
    for rank, det in candidates:
        prev = chosen.get(det.is_right)
        if prev is None or rank < prev[0]:
            chosen[det.is_right] = (rank, det)
    return [item[1] for item in chosen.values()]


class HandPoseBackend(ABC):
    """Abstract interface implemented by every 3D hand-pose backend."""

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Load model weights and initialize resources."""

    @abstractmethod
    def infer(self, frame_bgr: np.ndarray, confidence_threshold: float) -> List[HandDetection]:
        """Run inference on a single BGR frame and return canonical 21-keypoint detections."""

    def close(self) -> None:
        """Release model/GPU resources."""
