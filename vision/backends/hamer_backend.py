"""HaMeR 3D hand reconstruction backend with lightweight 2D hand detector & FP16/TRT.

MediaPipe Hands supplies 2D bounding boxes for HaMeR reconstruction.

Note on licenses:
  - HaMeR code & weights (https://github.com/geopavlakos/hamer): MIT License
  - MANO hand model (`MANO_RIGHT.pkl`): Non-commercial research license; must
    be obtained separately by the user from https://mano.is.tue.mpg.de/.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base import HandDetection, HandPoseBackend
from .mediapipe_backend import camera_hand_side


def _square_crop_and_normalize(
    frame_bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    is_right: bool,
    *,
    img_size: int = 256,
    rescale_factor: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Crop, square-pad, mirror left hand to canonical right-hand space, and normalize."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    box_size = max(x2 - x1, y2 - y1, 1.0) * float(rescale_factor)
    half = 0.5 * box_size

    src = np.array(
        [
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx - half, cy + half],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [float(img_size), 0.0],
            [0.0, float(img_size)],
        ],
        dtype=np.float32,
    )
    M = cv2.getAffineTransform(src, dst)
    crop_bgr = cv2.warpAffine(frame_bgr, M, (img_size, img_size), flags=cv2.INTER_LINEAR)
    if not is_right:
        crop_bgr = cv2.flip(crop_bgr, 1)

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    crop_norm = (crop_rgb - mean) / std
    crop_chw = np.transpose(crop_norm, (2, 0, 1)).astype(np.float32)
    center = np.array([cx, cy], dtype=np.float32)
    return crop_chw, center, float(box_size)


def _full_camera_translation(
    pred_cam: np.ndarray,
    center: np.ndarray,
    box_size: float,
    img_wh: Tuple[int, int],
    focal_length: float,
    is_right: bool,
) -> np.ndarray:
    """Convert HaMeR weak-perspective pred_cam (s, tx, ty) to full-image 3D translation."""
    s, tx, ty = [float(v) for v in pred_cam[:3]]
    if not is_right:
        tx = -tx
    w, h = float(img_wh[0]), float(img_wh[1])
    tz = (2.0 * focal_length) / max(box_size * s + 1e-9, 1e-6)
    cx_cam = tx + (2.0 * center[0] - w) / max(box_size * s + 1e-9, 1e-6)
    cy_cam = ty + (2.0 * center[1] - h) / max(box_size * s + 1e-9, 1e-6)
    return np.array([cx_cam, cy_cam, tz], dtype=np.float32)


def _project_full_image(
    joints_3d: np.ndarray,
    translation: np.ndarray,
    img_wh: Tuple[int, int],
    focal_length: float,
    is_right: bool,
) -> np.ndarray:
    """Project (21, 3) HaMeR joints into full-image pixel coordinates."""
    pts = np.asarray(joints_3d, dtype=np.float32).copy()
    if not is_right:
        pts[:, 0] *= -1.0
    cam_pts = pts + translation[None, :]
    z = np.clip(cam_pts[:, 2:3], 1e-5, None)
    u = focal_length * (cam_pts[:, 0:1] / z) + 0.5 * float(img_wh[0])
    v = focal_length * (cam_pts[:, 1:2] / z) + 0.5 * float(img_wh[1])
    return np.concatenate([u, v], axis=1).astype(np.float32)


class _MediaPipe2DBoxDetector:
    """Apache-2.0 lightweight 2D hand box detector powered by MediaPipe Hands."""

    def __init__(self, max_hands: int = 2) -> None:
        self.max_hands = int(max_hands)
        self._hands = None

    def load(self) -> None:
        import mediapipe as mp

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            model_complexity=0,
            min_detection_confidence=0.25,
            min_tracking_confidence=0.25,
        )

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float) -> List[Tuple[np.ndarray, str, float]]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks or not res.multi_handedness:
            return []
        boxes: List[Tuple[np.ndarray, str, float]] = []
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            score = float(handed.classification[0].score)
            if score < conf_thresh:
                continue
            xs = [p.x * w for p in lm.landmark]
            ys = [p.y * h for p in lm.landmark]
            bbox = np.array([min(xs), min(ys), max(xs), max(ys)], dtype=np.float32)
            side = camera_hand_side(handed.classification[0].label)
            boxes.append((bbox, side, score))
        return boxes

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None


class _TensorRTBackboneRunner:
    """Optional TensorRT FP16 engine wrapper for HaMeR forward pass.

    Expected engine bindings:
      - input:  `img` (B, 3, 256, 256) float16/float32
      - output: `pred_keypoints_3d` (B, 21, 3), `pred_cam` (B, 3)
    """

    def __init__(self, engine_path: Path, device: str = "cuda") -> None:
        self.engine_path = Path(engine_path)
        self.device = device
        self._engine = None
        self._context = None

    def load(self) -> None:
        import tensorrt as trt

        if not self.engine_path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self._context = self._engine.create_execution_context()

    def infer_crop(self, img_tensor) -> Dict[str, np.ndarray]:
        import torch

        x = img_tensor.contiguous().to(self.device)
        batch = x.shape[0]
        kp3d = torch.empty((batch, 21, 3), dtype=torch.float32, device=self.device)
        cam = torch.empty((batch, 3), dtype=torch.float32, device=self.device)
        self._context.set_input_shape("img", tuple(x.shape))
        self._context.set_tensor_address("img", int(x.data_ptr()))
        self._context.set_tensor_address("pred_keypoints_3d", int(kp3d.data_ptr()))
        self._context.set_tensor_address("pred_cam", int(cam.data_ptr()))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self._context.execute_async_v3(stream)
        torch.cuda.current_stream(self.device).synchronize()
        return {
            "pred_keypoints_3d": kp3d.cpu().numpy(),
            "pred_cam": cam.cpu().numpy(),
        }


class HaMeRBackend(HandPoseBackend):
    """Real-time HaMeR backend with MediaPipe 2D hand detector & FP16/TRT."""

    name = "hamer"

    def __init__(
        self,
        hamer_dir: Optional[str | Path] = None,
        checkpoint: Optional[str | Path] = None,
        trt_engine: Optional[str | Path] = None,
        device: str = "auto",
        fp16: bool = True,
        compile_backbone: bool = False,
        rescale_factor: float = 2.0,
        max_hands: int = 2,
        single_hand: bool = True,
        target_hand: Optional[str] = None,
    ) -> None:
        env_dir = os.environ.get("HAMER_DIR")
        self.hamer_dir = Path(hamer_dir or env_dir or "third_party/hamer")
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.trt_engine = Path(trt_engine) if trt_engine else None
        self.device_spec = device
        self.fp16 = bool(fp16)
        self.compile_backbone = bool(compile_backbone)
        self.rescale_factor = float(rescale_factor)
        self.max_hands = int(max_hands)
        self.single_hand = bool(single_hand)
        self.target_hand = target_hand if target_hand in ("left", "right") else None

        self._device = None
        self._detector = None
        self._model = None
        self._trt = None
        self._focal_base = 5000.0
        self._img_size = 256
        self._last_bbox: Optional[np.ndarray] = None
        self._miss_streak: int = 0

    def load(self) -> None:
        import torch

        if self.device_spec == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = str(self.device_spec)

        self._detector = _MediaPipe2DBoxDetector(max_hands=self.max_hands)
        self._detector.load()

        if self.trt_engine is not None:
            self._trt = _TensorRTBackboneRunner(self.trt_engine, device=self._device)
            self._trt.load()
            return

        if self.hamer_dir.is_dir() and str(self.hamer_dir) not in sys.path:
            sys.path.insert(0, str(self.hamer_dir))

        try:
            from hamer.models import DEFAULT_CHECKPOINT, load_hamer
        except Exception as exc:
            raise RuntimeError(
                f"Unable to import HaMeR from '{self.hamer_dir}'.\n"
                "Clone upstream HaMeR (MIT license) and place MANO_RIGHT.pkl in its _DATA/data/mano/ folder:\n"
                "  git clone https://github.com/geopavlakos/hamer.git third_party/hamer\n"
                "Or provide a compiled TensorRT FP16 engine via --hamer-trt.\n"
                f"Import error: {exc}"
            ) from exc

        ckpt = str(self.checkpoint) if self.checkpoint is not None else DEFAULT_CHECKPOINT
        prev_cwd = os.getcwd()
        try:
            if self.hamer_dir.is_dir():
                os.chdir(self.hamer_dir)
            model, model_cfg = load_hamer(ckpt)
        finally:
            os.chdir(prev_cwd)
        self._focal_base = float(getattr(model_cfg.EXTRA, "FOCAL_LENGTH", 5000.0))
        self._img_size = int(getattr(model_cfg.MODEL, "IMAGE_SIZE", 256))
        model = model.to(self._device).eval()
        if self.fp16 and self._device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")
        if self.compile_backbone and self._device.startswith("cuda"):
            model.backbone = torch.compile(model.backbone)
        self._model = model

    def _select_boxes(
        self, raw_boxes: List[Tuple[np.ndarray, str, float]]
    ) -> List[Tuple[np.ndarray, str, float]]:
        if not raw_boxes:
            self._miss_streak += 1
            if self._miss_streak > 10:
                self._last_bbox = None
            return []

        def _box_size(box: np.ndarray) -> float:
            return float(max(box[2] - box[0], box[3] - box[1], 1.0))

        def _box_center(box: np.ndarray) -> Tuple[float, float]:
            return (0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3]))

        if self.single_hand and self.target_hand:
            matching = [b for b in raw_boxes if b[1] == self.target_hand]

            def _is_near_prev(box: np.ndarray) -> bool:
                if self._last_bbox is None:
                    return False
                cx, cy = _box_center(box)
                lcx, lcy = _box_center(self._last_bbox)
                return float(np.hypot(cx - lcx, cy - lcy)) < 0.75 * _box_size(self._last_bbox)

            if matching:
                pool = matching
            elif self._last_bbox is not None:
                # Only rescue a label-flipped box if it spatially overlaps the
                # previously tracked target hand; never jump onto a distant opposite hand.
                pool = [b for b in raw_boxes if _is_near_prev(b[0])]
                if not pool:
                    self._miss_streak += 1
                    if self._miss_streak > 10:
                        self._last_bbox = None
                    return []
            else:
                # Initial acquisition: wait for a detection matching target_hand so we
                # do not lock onto the opposite hand when both are in view.
                return []

            def _rank(item):
                box, _side, sc = item
                return (1 if _is_near_prev(box) else 0, _box_size(box), sc)

            best_box, _, best_sc = max(pool, key=_rank)
            self._last_bbox = best_box.copy()
            self._miss_streak = 0
            return [(best_box, self.target_hand, best_sc)]

        if self.single_hand:
            best = max(raw_boxes, key=lambda b: (_box_size(b[0]), b[2]))
            self._last_bbox = best[0].copy()
            self._miss_streak = 0
            return [best]

        chosen: Dict[str, Tuple[np.ndarray, str, float]] = {}
        for item in sorted(raw_boxes, key=lambda b: (_box_size(b[0]), b[2]), reverse=True):
            if item[1] not in chosen:
                chosen[item[1]] = item
        return list(chosen.values())

    def infer(self, frame_bgr: np.ndarray, confidence_threshold: float) -> List[HandDetection]:
        if self._detector is None or (self._model is None and self._trt is None):
            raise RuntimeError("HaMeRBackend.load() must be called before infer()")

        import torch

        h, w = frame_bgr.shape[:2]
        raw_boxes = self._detector.detect(frame_bgr, confidence_threshold)
        selected = self._select_boxes(raw_boxes)
        if not selected:
            return []

        focal = (self._focal_base / float(self._img_size)) * float(max(w, h))
        detections: List[HandDetection] = []

        for bbox, side, score in selected:
            is_right = side == "right"
            crop_chw, center, box_size = _square_crop_and_normalize(
                frame_bgr,
                bbox,
                is_right,
                img_size=self._img_size,
                rescale_factor=self.rescale_factor,
            )
            img_t = torch.from_numpy(crop_chw[None]).to(self._device)
            if self._trt is not None:
                if self.fp16 and self._device.startswith("cuda"):
                    img_t = img_t.half()
                out = self._trt.infer_crop(img_t)
                kp3d = np.asarray(out["pred_keypoints_3d"][0, :21], dtype=np.float32)
                pred_cam = np.asarray(out["pred_cam"][0, :3], dtype=np.float32)
            else:
                use_amp = self.fp16 and self._device.startswith("cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = self._model({"img": img_t})
                kp3d = out["pred_keypoints_3d"][0, :21].float().cpu().numpy()
                pred_cam = out["pred_cam"][0, :3].float().cpu().numpy()

            if not np.isfinite(kp3d).all() or not np.isfinite(pred_cam).all():
                continue

            # Project raw MANO-origin kp3d (matching pred_cam) to full-image pixels;
            # only the 2D projection needs camera handedness here.
            trans = _full_camera_translation(pred_cam, center, box_size, (w, h), focal, is_right)
            kp_2d = _project_full_image(kp3d, trans, (w, h), focal, is_right)
            # Left crops already use canonical right-hand axes. Showcase
            # restores camera handedness once, after EMA filtering.
            joints_rel = kp3d - kp3d[0:1]

            detections.append(
                HandDetection(
                    joints_3d=joints_rel,
                    is_right=is_right,
                    confidence=float(score),
                    translation=trans,
                    keypoints_2d=kp_2d,
                )
            )
        return detections

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._model = None
        self._trt = None
