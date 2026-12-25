#!/usr/bin/env python3
"""Guided interactive hand calibration capture for any vision backend & camera.

Captures 21x3 3D hand keypoints for:
  1. Open palm (for `segment_scaling` and `pinch_scaling`)
  2. Thumb-to-index / middle / ring / pinky pinches (for `pinch_thresholds`)

Outputs a JSON capture file consumed by `scripts/calibrate_fit.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from backends import create_backend, resolve_backend, select_nearest_detections
from vision_runner import draw_skeleton_2d

PINCH_FINGERS = (
    ("index", 8, "食指 (Index)"),
    ("middle", 12, "中指 (Middle)"),
    ("ring", 16, "无名指 (Ring)"),
    ("pinky", 20, "小指 (Pinky)"),
)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive hand calibration capture")
    p.add_argument("--backend", choices=("mediapipe", "hamer"), default="hamer")
    p.add_argument("--hand", choices=("left", "right"), default="right")
    p.add_argument("--camera", type=str, default="0")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--hamer-dir", type=str, default=None)
    p.add_argument("--hamer-ckpt", type=str, default=None)
    p.add_argument("--hamer-trt", type=str, default=None)
    p.add_argument("--open-frames", type=int, default=35)
    p.add_argument("--pinch-frames", type=int, default=25)
    p.add_argument("--countdown", type=float, default=2.5)
    p.add_argument("--no-window", action="store_true", help="Disable OpenCV preview window")
    p.add_argument("--output", type=Path, required=True, help="Output JSON capture path")
    return p.parse_args(argv)


def _draw_hud(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    det=None,
    pinch_tip_idx: Optional[int] = None,
) -> np.ndarray:
    vis = frame.copy()
    if det is not None and det.keypoints_2d is not None:
        draw_skeleton_2d(vis, det.keypoints_2d, det.is_right)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 76), (20, 20, 20), -1)
    cv2.putText(vis, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    extra = ""
    if det is not None and pinch_tip_idx is not None:
        dist_cm = float(np.linalg.norm(det.joints_3d[4] - det.joints_3d[pinch_tip_idx]) * 100.0)
        extra = f" | dist: {dist_cm:.2f} cm"
    cv2.putText(vis, subtitle + extra, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 240, 140), 2, cv2.LINE_AA)
    return vis


def _capture_stage(
    cap,
    backend,
    *,
    stage_title: str,
    prompt_zh: str,
    target_hand: str,
    conf: float,
    target_frames: int,
    countdown: float,
    show_window: bool,
    pinch_tip_idx: Optional[int] = None,
) -> List[List[List[float]]]:
    print(f"\n=== {stage_title} ===", flush=True)
    print(prompt_zh, flush=True)
    print("准备好后按 Enter 开始倒计时采集（在预览窗口按 Q 可随时中止）...", flush=True)

    # Wait for Enter in terminal while keeping camera warm (non-blocking if no window).
    if show_window:
        # Show live preview until user presses Space/Enter in OpenCV window OR Enter in terminal?
        # Keep it simple & reliable: press SPACE or ENTER in preview window to start.
        print("  -> 请点击预览窗口，按 [空格] 或 [Enter] 开始采集（按 Q 退出）", flush=True)
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            dets = select_nearest_detections(
                backend.infer(frame, conf), conf, single_hand=True, target_hand=target_hand
            )
            det = dets[0] if dets else None
            vis = _draw_hud(frame, stage_title, "Press SPACE/ENTER to start (Q=quit)", det, pinch_tip_idx)
            cv2.imshow("Dex5-S Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 10, 32):  # Enter or Space
                break
            if key in (27, ord("q"), ord("Q")):
                raise KeyboardInterrupt("User aborted calibration")
    else:
        try:
            input()
        except EOFError:
            pass

    # Countdown while keeping stream live
    t_end = time.monotonic() + countdown
    last_sec = None
    while time.monotonic() < t_end:
        rem = t_end - time.monotonic()
        sec = int(np.ceil(rem))
        if sec != last_sec:
            print(f"  倒计时 {sec}...", flush=True)
            last_sec = sec
        ok, frame = cap.read()
        if ok and show_window:
            dets = select_nearest_detections(
                backend.infer(frame, conf), conf, single_hand=True, target_hand=target_hand
            )
            vis = _draw_hud(frame, stage_title, f"Hold pose... {sec}s", dets[0] if dets else None, pinch_tip_idx)
            cv2.imshow("Dex5-S Calibration", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                raise KeyboardInterrupt("User aborted calibration")

    samples: List[List[List[float]]] = []
    pinch_dists_cm: List[float] = []
    print(f"  正在采集 {target_frames} 帧，请保持姿势稳定...", flush=True)
    while len(samples) < target_frames:
        ok, frame = cap.read()
        if not ok:
            continue
        dets = select_nearest_detections(
            backend.infer(frame, conf), conf, single_hand=True, target_hand=target_hand
        )
        det = dets[0] if dets else None
        if det is not None:
            pts = det.joints_3d - det.joints_3d[0:1]
            samples.append(pts.astype(float).tolist())
            if pinch_tip_idx is not None:
                pinch_dists_cm.append(float(np.linalg.norm(pts[4] - pts[pinch_tip_idx]) * 100.0))
        if show_window:
            vis = _draw_hud(
                frame,
                stage_title,
                f"Capturing {len(samples)}/{target_frames}",
                det,
                pinch_tip_idx,
            )
            cv2.imshow("Dex5-S Calibration", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                raise KeyboardInterrupt("User aborted calibration")

    if pinch_dists_cm:
        med = float(np.median(pinch_dists_cm))
        print(f"  采集完成 ({len(samples)} 帧) — 实测对指距离中位数: {med:.2f} cm", flush=True)
    else:
        print(f"  采集完成 ({len(samples)} 帧)", flush=True)
    return samples


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    args.backend = resolve_backend(args.backend, args.device)
    show_window = not args.no_window

    backend = create_backend(
        args.backend,
        max_hands=2,
        confidence=args.conf,
        device=args.device,
        hamer_dir=args.hamer_dir,
        hamer_ckpt=args.hamer_ckpt,
        hamer_trt=args.hamer_trt,
        single_hand=True,
        target_hand=args.hand,
    )
    print(f"正在加载视觉后端 ({args.backend})...", flush=True)
    backend.load()

    source = int(args.camera) if args.camera.isdecimal() else args.camera
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        backend.close()
        raise RuntimeError(f"无法打开相机: {args.camera}")

    try:
        open_samples = _capture_stage(
            cap,
            backend,
            stage_title="Step 1/5: Open Hand",
            prompt_zh=f"请伸出【{args.hand}】手，五指自然张开伸直正对摄像头。",
            target_hand=args.hand,
            conf=args.conf,
            target_frames=args.open_frames,
            countdown=args.countdown,
            show_window=show_window,
        )

        pinch_samples: Dict[str, List[List[List[float]]]] = {}
        for idx, (finger, tip_idx, label_zh) in enumerate(PINCH_FINGERS, start=2):
            pinch_samples[finger] = _capture_stage(
                cap,
                backend,
                stage_title=f"Step {idx}/5: Pinch {finger.title()}",
                prompt_zh=f"请用大拇指与【{label_zh}】指尖自然捏紧（其余手指放松微张）。",
                target_hand=args.hand,
                conf=args.conf,
                target_frames=args.pinch_frames,
                countdown=args.countdown,
                show_window=show_window,
                pinch_tip_idx=tip_idx,
            )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": args.backend,
            "hand": args.hand,
            "camera": str(args.camera),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "open_hand": open_samples,
            "pinches": pinch_samples,
        }
        args.output.write_text(json.dumps(payload))
        print(f"\n标定数据已保存至: {args.output}", flush=True)
        return 0
    except KeyboardInterrupt:
        print("\n标定已取消。", flush=True)
        return 130
    finally:
        cap.release()
        backend.close()
        if show_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
