"""MediaPipe Hands backend (Apache-2.0, CPU-friendly, zero external checkpoints)."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .base import HandDetection, HandPoseBackend


def camera_hand_side(label: str) -> str:
    """MediaPipe assumes selfie input. Both runners infer on unmirrored frames."""
    return {"left": "right", "right": "left"}[label.lower()]


class MediaPipeHandBackend(HandPoseBackend):
    """Lightweight Apache-2.0 3D hand-pose backend powered by MediaPipe Hands."""

    name = "mediapipe"

    def __init__(
        self,
        max_hands: int = 2,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.max_hands = int(max_hands)
        self.model_complexity = int(model_complexity)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self._hands = None

    def load(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is required for --backend mediapipe. "
                "Install it with: pip install mediapipe"
            ) from exc

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def infer(self, frame_bgr: np.ndarray, confidence_threshold: float) -> List[HandDetection]:
        if self._hands is None:
            raise RuntimeError("MediaPipeHandBackend.load() must be called before infer()")

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)

        if not result.multi_hand_world_landmarks or not result.multi_handedness:
            return []

        detections: List[HandDetection] = []
        img_landmarks_list = result.multi_hand_landmarks or [None] * len(result.multi_hand_world_landmarks)
        for world_lm, img_lm, handed in zip(
            result.multi_hand_world_landmarks,
            img_landmarks_list,
            result.multi_handedness,
        ):
            cls = handed.classification[0]
            score = float(cls.score)
            if score < confidence_threshold:
                continue

            is_right = camera_hand_side(cls.label) == "right"

            joints_3d = np.array(
                [[lm.x, lm.y, lm.z] for lm in world_lm.landmark],
                dtype=np.float32,
            )
            if joints_3d.shape != (21, 3) or not np.isfinite(joints_3d).all():
                continue

            # Anchor at wrist for consistent wrist-relative representation.
            joints_3d = joints_3d - joints_3d[0:1]

            # Both output streams reflect canonical left-hand X back to camera axes.
            if not is_right:
                joints_3d[:, 0] *= -1

            kp_2d = None
            translation = np.array([0.0, 0.0, 0.5], dtype=np.float32)
            if img_lm is not None:
                kp_2d = np.array(
                    [[lm.x * w, lm.y * h] for lm in img_lm.landmark],
                    dtype=np.float32,
                )
                xs = [lm.x for lm in img_lm.landmark]
                ys = [lm.y for lm in img_lm.landmark]
                # Larger hand bounding box in image space implies closer distance to camera.
                box_size = max(max(xs) - min(xs), max(ys) - min(ys), 0.02)
                wrist_2d = img_lm.landmark[0]
                translation = np.array(
                    [float(wrist_2d.x - 0.5), float(wrist_2d.y - 0.5), float(0.2 / box_size)],
                    dtype=np.float32,
                )

            detections.append(
                HandDetection(
                    joints_3d=joints_3d,
                    is_right=is_right,
                    confidence=score,
                    translation=translation,
                    keypoints_2d=kp_2d,
                )
            )
        return detections

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
