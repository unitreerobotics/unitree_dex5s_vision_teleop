#!/usr/bin/env python3
"""Unified multi-backend 3D hand-pose vision runner for Dex5-S teleoperation.

Supports HaMeR and MediaPipe
with shared LiveCamera hot-switching, HandEMA temporal smoothing, RuntimeTuning,
and non-blocking ShowcaseStreamer HTTP publishing.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
import torch

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from backends import HAND21_EDGES, create_backend, resolve_backend, select_nearest_detections
from hand_ema import HandEMA
from live_camera import LiveCamera
from runtime_tuning import RuntimeTuning
from showcase_stream import ShowcaseStreamer


def draw_skeleton_2d(image: np.ndarray, points_2d: np.ndarray, is_right: bool) -> None:
    """Draw 21-keypoint 2D skeleton overlay on BGR frame."""
    if points_2d is None or points_2d.shape != (21, 2) or not np.isfinite(points_2d).all():
        return
    color = (0, 220, 120) if is_right else (240, 160, 40)
    pts = np.round(points_2d).astype(np.int32)
    for a, b in HAND21_EDGES:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(image, (int(x), int(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-backend 3D hand-pose vision runner")
    parser.add_argument("--backend", choices=("mediapipe", "hamer"), default="hamer")
    parser.add_argument("--camera", type=str, default="0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--ema-alpha", type=float, default=0.5)
    parser.add_argument("--ema-reset-after", type=float, default=0.5)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--runtime-config", "--ema-config", dest="runtime_config", type=str, default=None)
    parser.add_argument("--live-camera-config", type=str, default=None)
    parser.add_argument("--camera-status", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--showcase-url", type=str, default=None)
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument("--hamer-dir", type=str, default=None)
    parser.add_argument("--hamer-ckpt", type=str, default=None)
    parser.add_argument("--hamer-trt", type=str, default=None)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on HaMeR backbone")
    parser.add_argument("--multi-hand", action="store_true", help="Track up to one left and one right hand instead of only the single nearest hand")
    parser.add_argument("--hand", choices=("any", "left", "right"), default="any", help="Optional target hand side filter")
    return parser.parse_args(argv)


class AsyncLiveCamera:
    """Background grabber thread that keeps only the newest camera frame so inference never blocks on USB I/O."""

    def __init__(self, inner: LiveCamera) -> None:
        self._inner = inner
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._frame = None
        self._seq = 0
        self._consumed_seq = 0
        self._generation = 0
        self._meta = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def generation(self) -> int:
        with self._cond:
            return self._generation

    def metadata(self):
        with self._cond:
            return self._meta

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._inner.read()
            if not ok or frame is None:
                continue
            gen = self._inner.generation
            meta = self._inner.metadata()
            with self._cond:
                self._frame = frame
                self._generation = gen
                self._meta = meta
                self._seq += 1
                self._cond.notify()

    def read(self, timeout: float = 0.25):
        with self._cond:
            if self._seq == self._consumed_seq:
                self._cond.wait(timeout=timeout)
            if self._seq == self._consumed_seq or self._frame is None:
                return False, None
            self._consumed_seq = self._seq
            return True, self._frame

    def release(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self._inner.release()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    args.backend = resolve_backend(args.backend, args.device)
    single_hand = not args.multi_hand
    target_hand = None if args.hand == "any" else args.hand
    backend = create_backend(
        args.backend,
        max_hands=args.max_hands,
        confidence=args.conf,
        device=args.device,
        hamer_dir=args.hamer_dir,
        hamer_ckpt=args.hamer_ckpt,
        hamer_trt=args.hamer_trt,
        compile_backbone=args.compile,
        single_hand=single_hand,
        target_hand=target_hand,
    )
    backend.load()
    print(f"Vision backend '{backend.name}' ready.", flush=True)

    source = int(args.camera) if args.camera.isdecimal() else args.camera
    if args.live_camera_config:
        cap = AsyncLiveCamera(
            LiveCamera(
                args.live_camera_config,
                args.camera_status,
                args.camera,
                args.width,
                args.height,
                args.fps,
            )
        )
    else:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        if not cap.isOpened():
            backend.close()
            raise RuntimeError(f"Cannot open camera/video source: {args.camera}")

    ema = HandEMA(alpha=args.ema_alpha, reset_after=args.ema_reset_after)
    tuning = RuntimeTuning(args.ema_alpha, args.conf)
    showcase = ShowcaseStreamer(args.showcase_url) if args.showcase_url else None

    frame_idx = 0
    camera_generation = 0
    perf_last_log = time.monotonic()
    perf_frames = 0
    perf_detected = 0
    left_candidates = right_candidates = 0
    perf_cap_ms = 0.0
    perf_infer_ms = 0.0
    perf_post_ms = 0.0
    try:
        while True:
            t_cap0 = time.perf_counter()
            ok, frame = cap.read()
            t_cap1 = time.perf_counter()
            if args.live_camera_config:
                if not ok:
                    continue
                if camera_generation != cap.generation:
                    camera_generation = cap.generation
                    ema.state.clear()
            elif not ok:
                break

            capture_ts_ns = time.time_ns()
            capture_time = time.monotonic()
            tuning.refresh(args.runtime_config, capture_time)
            if not args.no_ema:
                ema.alpha = tuning.alpha
            ema.expire(capture_time)

            display = frame.copy() if (not args.no_visualize or showcase is not None) else None
            t_inf0 = time.perf_counter()
            detections = backend.infer(frame, tuning.confidence)
            t_inf1 = time.perf_counter()
            selected = select_nearest_detections(
                detections,
                tuning.confidence,
                single_hand=single_hand,
                target_hand=target_hand,
            )

            showcase_hands = []
            for det in selected:
                joints_t = torch.from_numpy(det.joints_3d.astype(np.float32))
                trans_t = (
                    torch.from_numpy(det.translation.astype(np.float32))
                    if det.translation is not None
                    else None
                )
                if args.no_ema:
                    joints_np = det.joints_3d
                else:
                    filtered = ema.update(joints_t, det.is_right, capture_time, trans_t)
                    if filtered is None:
                        continue
                    joints_np = filtered[0].cpu().numpy()

                if showcase is not None:
                    showcase_hands.append((joints_np, det.side_float, det.confidence))
                if display is not None and det.keypoints_2d is not None:
                    draw_skeleton_2d(display, det.keypoints_2d, det.is_right)

            if showcase is not None and display is not None:
                showcase.send_frame(
                    cv2.flip(display, 1) if args.mirror else display,
                    showcase_hands,
                    frame_idx,
                    ema_alpha=ema.alpha,
                    confidence_threshold=tuning.confidence,
                    input_metadata=cap.metadata() if args.live_camera_config else None,
                )
            if not args.no_visualize and display is not None:
                cv2.imshow(f"Dex5-S Vision ({backend.name})", display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break

            t_post1 = time.perf_counter()
            perf_frames += 1
            for det in detections:
                if det.is_right:
                    right_candidates += 1
                else:
                    left_candidates += 1
            if selected:
                perf_detected += 1
            perf_cap_ms += (t_cap1 - t_cap0) * 1000.0
            perf_infer_ms += (t_inf1 - t_inf0) * 1000.0
            perf_post_ms += (t_post1 - t_inf1) * 1000.0
            now_mono = time.monotonic()
            if now_mono - perf_last_log >= 5.0 and perf_frames > 0:
                elapsed = now_mono - perf_last_log
                fps = perf_frames / elapsed
                sent_info = f" | sent={showcase.sent} dropped={showcase.dropped}" if showcase is not None else ""
                print(
                    f"[perf] backend={backend.name} fps={fps:.1f} | "
                    f"cap={perf_cap_ms/perf_frames:.1f}ms infer={perf_infer_ms/perf_frames:.1f}ms "
                    f"post={perf_post_ms/perf_frames:.1f}ms | candidates_left={left_candidates} "
                    f"candidates_right={right_candidates} target={args.hand} hands={perf_detected}/{perf_frames}{sent_info}",
                    flush=True,
                )
                perf_last_log = now_mono
                perf_frames = 0
                perf_detected = 0
                left_candidates = right_candidates = 0
                perf_cap_ms = perf_infer_ms = perf_post_ms = 0.0

            frame_idx += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        backend.close()
        if showcase is not None:
            showcase.close()
        if not args.no_visualize:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
