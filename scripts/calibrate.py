#!/usr/bin/env python3
"""One-command interactive calibration orchestrator for Dex5-S Vision Teleop.

Runs:
  1. `vision/calibrate_capture.py` in `vision_python`.
  2. `scripts/calibrate_fit.py` in `retarget_python` (uses retarget/ + Pinocchio
     to compute Dex5-S `segment_scaling`, `pinch_scaling`, and `pinch_thresholds`).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import demo  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive Dex5-S hand & pinch calibration")
    p.add_argument("--config", default="config/exhibition.json", help="Exhibition config JSON")
    p.add_argument("--backend", choices=("mediapipe", "hamer"), default=None, help="Override vision backend")
    p.add_argument("--hand", choices=("left", "right"), default=None, help="Override target hand side")
    p.add_argument("--camera", type=str, default=None, help="Override camera index or /dev/videoX")
    p.add_argument("--output", type=Path, default=None, help="Optional output YAML path (defaults to retarget.config)")
    p.add_argument("--no-window", action="store_true", help="Run in terminal-only mode without OpenCV preview window")
    p.add_argument("--dry-run", action="store_true", help="Compute and print parameters without modifying YAML")
    p.add_argument("--capture-file", type=Path, default=ROOT / "runtime/calibration_capture.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = demo.load_config(args.config)
    if args.hand:
        config["retarget"]["hand"] = args.hand
    if args.backend:
        config["input"]["backend"] = args.backend
    if args.camera is not None:
        config["input"]["camera"] = args.camera

    children = demo.commands(config, "live", no_hardware=True)
    showcase_child, vision_child = children[0], children[1]
    retarget_python = showcase_child["command"][0]
    backend = vision_child["backend"]
    vision_python = vision_child["command"][0]

    inp = config["input"]
    hand = config["retarget"]["hand"]
    retarget_yaml = demo.local_path(config["retarget"]["config"])

    capture_cmd = [
        vision_python,
        str(ROOT / "vision/calibrate_capture.py"),
        "--backend", backend,
        "--hand", hand,
        "--camera", str(inp["camera"]),
        "--width", str(inp["width"]),
        "--height", str(inp["height"]),
        "--conf", str(inp.get("confidence", 0.25)),
        "--device", str(inp.get("device", "auto")),
        "--output", str(args.capture_file),
    ]
    if backend == "hamer":
        capture_cmd.extend(["--hamer-dir", str(demo.hamer_dir(config))])
        if inp.get("hamer_ckpt"):
            capture_cmd.extend(["--hamer-ckpt", str(demo.local_path(inp["hamer_ckpt"]))])
        if inp.get("hamer_trt"):
            capture_cmd.extend(["--hamer-trt", str(demo.local_path(inp["hamer_trt"]))])
    if args.no_window or not vision_child["env"].get("DISPLAY"):
        capture_cmd.append("--no-window")

    vision_env = dict(vision_child["env"])
    # Ensure interactive OpenCV window can use DISPLAY if present.
    if os.environ.get("DISPLAY") and "DISPLAY" not in vision_env:
        vision_env["DISPLAY"] = os.environ["DISPLAY"]

    print(f"[1/2] 启动手部标定采集 (backend={backend}, hand={hand}, camera={inp['camera']})...", flush=True)
    res = subprocess.run(capture_cmd, cwd=ROOT, env=vision_env)
    if res.returncode != 0:
        return res.returncode

    fit_cmd = [
        retarget_python,
        str(ROOT / "scripts/calibrate_fit.py"),
        "--capture", str(args.capture_file),
        "--retarget-config", str(retarget_yaml),
    ]
    if args.output:
        fit_cmd.extend(["--output", str(args.output)])
    if args.dry_run:
        fit_cmd.append("--dry-run")

    print("\n[2/2] 正在基于 Dex5-S URDF 计算并写入标定参数...", flush=True)
    res_fit = subprocess.run(fit_cmd, cwd=ROOT, env=showcase_child["env"])
    return res_fit.returncode


if __name__ == "__main__":
    raise SystemExit(main())
