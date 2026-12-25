"""Convert wrist-relative landmarks into weighted Dex5-S motion targets."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import FINGERS

# Ten unique fingertip pairs, starting with the four thumb contacts.
START, END = np.triu_indices(5, 1)


def wrist_coordinates(points, side):
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite XYZ landmarks")
    local = points - points[0]
    palm = local[[0, 5, 9]]
    centered = palm - palm.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered)
    if singular[1] < 1e-10:
        raise ValueError("Wrist, index and middle landmarks cannot define a palm plane")
    normal = axes[-1]
    forward = local[9] - np.sum(local[9] * normal) * normal
    forward /= np.linalg.norm(forward)
    lateral = np.cross(forward, normal)
    if (np.sum(lateral * (centered[1] - centered[2])) < 0) != (side == "left"):
        lateral *= -1
        normal *= -1
    return local @ np.column_stack((normal, lateral, forward))


@dataclass
class Targets:
    posture: np.ndarray
    anchors: np.ndarray
    pairs: np.ndarray
    directions: np.ndarray
    pinch: np.ndarray


class LandmarkMapper:
    def __init__(self, settings, side):
        self.side = side
        self.settings = settings
        angles = settings.get("mediapipe_rotation", {})
        angles = {**angles, **angles.get("default", {}), **angles.get(side, {})}
        self.rotation = Rotation.from_euler(
            "xyz", [angles.get(axis, 0) for axis in "xyz"], degrees=True
        ).as_matrix()
        scales = settings.get("segment_scaling", {})
        self.scale = np.array([scales.get(f, [1.0] * 4) for f in FINGERS], dtype=float)
        if self.scale.shape != (5, 4):
            raise ValueError("Expected four segment scales per finger")
        thresholds = settings.get("pinch_thresholds", {})
        limits = [thresholds.get(f, {}) for f in FINGERS[1:]]
        self.close = np.array([v.get("d1", 2.0) for v in limits])
        self.open = np.array([v.get("d2", 4.0) for v in limits])
        if np.any(self.close >= self.open):
            raise ValueError("Pinch thresholds require d1 < d2")
        self.maximum = np.clip(settings.get("alpha", 0.7), 0.0, 1.0)

    def transform(self, points):
        return wrist_coordinates(points, self.side) @ self.rotation.T

    def build(self, local):
        cfg = self.settings
        fingers = local[1:].reshape(5, 4, 3) * 100
        spans = np.diff(fingers, axis=1, prepend=0.0)
        chain = np.cumsum(spans * self.scale[..., None], axis=1)
        tips = fingers[:, -1]
        pairs = tips[END] - tips[START]
        distances = np.linalg.norm(local[8::4] - local[4], axis=1) * 100
        active = np.clip(
            (self.open - distances) / (self.open - self.close + 1e-8), 0.0, self.maximum
        )
        pinch = np.r_[active.max(), active]
        blend = pinch[:, None] / (self.maximum + 1e-8)
        anchors = chain[:, -1] * (1 - blend) + blend * (
            tips * cfg.get("pinch_scaling", 1.0)
        )
        distal = local[4::4] - local[3::4]
        directions = np.array([v / (np.linalg.norm(v) + 1e-8) for v in distal])

        return Targets(
            posture=chain[:, 1:],
            anchors=anchors,
            pairs=pairs * cfg.get("inter_tip_scaling", 1.0),
            directions=directions,
            pinch=pinch,
        )
