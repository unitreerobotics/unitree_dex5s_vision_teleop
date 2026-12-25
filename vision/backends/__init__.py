"""Pluggable 3D hand-pose backend registry."""
from __future__ import annotations

from typing import Any

from .base import (
    HAND21_EDGES,
    HAND21_JOINT_NAMES,
    HandDetection,
    HandPoseBackend,
    normalize_wrist_relative,
    select_nearest_detections,
)
from .hamer_backend import HaMeRBackend
from .mediapipe_backend import MediaPipeHandBackend

SUPPORTED_BACKENDS = ("mediapipe", "hamer")


def resolve_backend(name: str, device: str) -> str:
    if name == "hamer":
        import torch
        if device == "cpu" or not torch.cuda.is_available():
            print("使用 CPU，自动切换到 MediaPipe。", flush=True)
            return "mediapipe"
    return name


def create_backend(name: str, **kwargs: Any) -> HandPoseBackend:
    """Instantiate a hand-pose backend by name."""
    key = (name or "").strip().lower()
    if key == "mediapipe":
        return MediaPipeHandBackend(
            max_hands=kwargs.get("max_hands", 2),
            model_complexity=kwargs.get("model_complexity", 1),
            min_detection_confidence=kwargs.get("confidence", 0.5),
            min_tracking_confidence=kwargs.get("confidence", 0.5),
        )
    if key == "hamer":
        return HaMeRBackend(
            hamer_dir=kwargs.get("hamer_dir"),
            checkpoint=kwargs.get("hamer_ckpt"),
            trt_engine=kwargs.get("hamer_trt"),
            device=kwargs.get("device", "auto"),
            fp16=kwargs.get("fp16", True),
            compile_backbone=kwargs.get("compile_backbone", False),
            max_hands=kwargs.get("max_hands", 2),
            single_hand=kwargs.get("single_hand", True),
            target_hand=kwargs.get("target_hand"),
        )
    raise ValueError(f"Unsupported backend '{name}'. Choose from: {', '.join(SUPPORTED_BACKENDS)}")


__all__ = [
    "HAND21_EDGES",
    "HAND21_JOINT_NAMES",
    "SUPPORTED_BACKENDS",
    "HaMeRBackend",
    "HandDetection",
    "HandPoseBackend",
    "MediaPipeHandBackend",
    "create_backend",
    "resolve_backend",
    "normalize_wrist_relative",
    "select_nearest_detections",
]
