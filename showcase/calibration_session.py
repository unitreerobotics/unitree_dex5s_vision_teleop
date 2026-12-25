"""Live interactive hand & pinch calibration session for the Web showcase UI.

Captures 21x3 hand keypoints directly from the live `/api/frame` stream, fits
`segment_scaling`, `pinch_scaling`, and `pinch_thresholds` against the loaded
robot URDF neutral-pose FK, writes `config/retarget.yaml` (with timestamped
backup), and triggers an in-process hot-reload of the live Retargeter.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import threading
from typing import Dict, List, Optional

import numpy as np
from ruamel.yaml import YAML

NON_THUMB_FINGERS = ("index", "middle", "ring", "pinky")
FINGER_CHAINS = {
    "thumb": (0, 1, 2, 3, 4),
    "index": (0, 5, 6, 7, 8),
    "middle": (0, 9, 10, 11, 12),
    "ring": (0, 13, 14, 15, 16),
    "pinky": (0, 17, 18, 19, 20),
}
PINCH_TIP_INDEX = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}

STEPS = (
    {"key": "open_hand", "title": "1/5 五指张开", "prompt": "五指自然伸直张开，正对摄像头", "target": 30, "tip_idx": None},
    {"key": "index", "title": "2/5 食指对指", "prompt": "大拇指与食指指尖自然捏紧", "target": 25, "tip_idx": 8},
    {"key": "middle", "title": "3/5 中指对指", "prompt": "大拇指与中指指尖自然捏紧", "target": 25, "tip_idx": 12},
    {"key": "ring", "title": "4/5 无名指对指", "prompt": "大拇指与无名指指尖自然捏紧", "target": 25, "tip_idx": 16},
    {"key": "pinky", "title": "5/5 小指对指", "prompt": "大拇指与小指指尖自然捏紧", "target": 25, "tip_idx": 20},
)


def _fit_from_samples(
    open_frames: List[np.ndarray],
    pinch_frames: Dict[str, List[np.ndarray]],
    robot_segs: Dict[str, np.ndarray],
    robot_index_reach: float,
) -> dict:
    arr_open = np.asarray(open_frames, dtype=np.float64)
    segment_scaling: Dict[str, List[float]] = {}
    for fname, (w, mcp, pip, dip, tip) in FINGER_CHAINS.items():
        d0 = np.median(np.linalg.norm(arr_open[:, mcp] - arr_open[:, w], axis=1))
        d1 = np.median(np.linalg.norm(arr_open[:, pip] - arr_open[:, mcp], axis=1))
        d2 = np.median(np.linalg.norm(arr_open[:, dip] - arr_open[:, pip], axis=1))
        d3 = np.median(np.linalg.norm(arr_open[:, tip] - arr_open[:, dip], axis=1))
        h = np.maximum(np.array([d0, d1, d2, d3], dtype=np.float64), 1e-4)
        ratios = np.clip(robot_segs[fname] / h, 0.4, 2.5)
        segment_scaling[fname] = [round(float(x), 3) for x in ratios]

    human_reach = float(np.median(np.linalg.norm(arr_open[:, 8] - arr_open[:, 0], axis=1)))
    pinch_scaling = round(float(np.clip(robot_index_reach / max(human_reach, 1e-4), 0.5, 2.0)), 4)

    pinch_thresholds: Dict[str, Dict[str, float]] = {}
    measured_cm: Dict[str, float] = {}
    for fname in NON_THUMB_FINGERS:
        samples = pinch_frames.get(fname)
        if not samples:
            continue
        arr = np.asarray(samples, dtype=np.float64)
        tip_idx = PINCH_TIP_INDEX[fname]
        dists_cm = np.linalg.norm(arr[:, 4] - arr[:, tip_idx], axis=1) * 100.0
        med_cm = float(np.median(dists_cm))
        p80_cm = float(np.percentile(dists_cm, 80))
        t_d1 = round(float(np.clip(max(med_cm + 0.5, p80_cm + 0.25), 0.8, 4.5)), 2)
        t_d2 = round(float(np.clip(max(t_d1 + 1.2, t_d1 * 1.85), t_d1 + 0.8, 7.5)), 2)
        pinch_thresholds[fname] = {"d1": t_d1, "d2": t_d2}
        measured_cm[fname] = round(med_cm, 2)

    return {
        "segment_scaling": segment_scaling,
        "pinch_scaling": pinch_scaling,
        "pinch_thresholds": pinch_thresholds,
        "measured_cm": measured_cm,
    }


def _save_retarget_yaml(config_path: Path, fitted: dict) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = config_path.with_name(f"{config_path.name}.bak-{stamp}")
    if config_path.exists():
        shutil.copy2(config_path, backup_path)

    ryaml = YAML()
    ryaml.preserve_quotes = True
    with open(config_path) as f:
        doc = ryaml.load(f)

    rt = doc.setdefault("retarget", {})
    rt["pinch_scaling"] = float(fitted["pinch_scaling"])
    seg_section = rt.setdefault("segment_scaling", {})
    for fname, vals in fitted["segment_scaling"].items():
        seg_section[fname] = list(vals)
    if fitted.get("pinch_thresholds"):
        pt_section = rt.setdefault("pinch_thresholds", {})
        for fname, vals in fitted["pinch_thresholds"].items():
            pt_section[fname] = {"d1": float(vals["d1"]), "d2": float(vals["d2"])}

    with open(config_path, "w") as f:
        ryaml.dump(doc, f)
    return backup_path


class CalibrationSession:
    """Thread-safe interactive calibration state machine for the web console."""

    def __init__(self, config_path: Path, hand: str, retargeter) -> None:
        self.config_path = Path(config_path)
        self.hand = hand
        self._robot_segs, self._robot_reach = retargeter.measurements()
        self._lock = threading.Lock()
        self._status = "idle"  # idle | ready | capturing | review | applied
        self._step_index = 0
        self._open_samples: List[np.ndarray] = []
        self._pinch_samples: Dict[str, List[np.ndarray]] = {}
        self._live_pinch_cm: Optional[float] = None
        self._hand_visible = False
        self._result: Optional[dict] = None
        self._backup_name: Optional[str] = None
        self._message = "点击“开始标定”按提示完成 5 步手部校准。"
        self._reload_pending = False

    def read(self) -> dict:
        with self._lock:
            step = STEPS[self._step_index] if self._step_index < len(STEPS) else None
            collected = 0
            target = 0
            if step is not None:
                target = step["target"]
                collected = (
                    len(self._open_samples)
                    if step["key"] == "open_hand"
                    else len(self._pinch_samples.get(step["key"], []))
                )
            return {
                "status": self._status,
                "hand": self.hand,
                "step_index": self._step_index,
                "total_steps": len(STEPS),
                "step": step,
                "collected": collected,
                "target": target,
                "hand_visible": self._hand_visible,
                "live_pinch_cm": self._live_pinch_cm,
                "result": self._result,
                "backup": self._backup_name,
                "message": self._message,
            }

    def observe(self, points: Optional[np.ndarray]) -> None:
        """Feed live 21x3 wrist-relative hand keypoints from the main showcase loop."""
        with self._lock:
            if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
                self._hand_visible = False
                self._live_pinch_cm = None
                return

            pts = np.asarray(points, dtype=np.float64)
            pts = pts - pts[0:1]
            self._hand_visible = True

            step = STEPS[self._step_index] if self._step_index < len(STEPS) else None
            if step is not None and step["tip_idx"] is not None:
                tip_idx = step["tip_idx"]
                self._live_pinch_cm = round(float(np.linalg.norm(pts[4] - pts[tip_idx]) * 100.0), 2)
            else:
                self._live_pinch_cm = None

            if self._status != "capturing" or step is None:
                return

            key = step["key"]
            if key == "open_hand":
                self._open_samples.append(pts)
                count = len(self._open_samples)
            else:
                buf = self._pinch_samples.setdefault(key, [])
                buf.append(pts)
                count = len(buf)

            if count >= step["target"]:
                self._advance_locked()

    def _advance_locked(self) -> None:
        self._step_index += 1
        if self._step_index >= len(STEPS):
            self._finish_locked()
        else:
            step = STEPS[self._step_index]
            self._status = "ready"
            self._message = f"请摆好姿势：{step['prompt']}，然后点击“采集本步”。"

    def _finish_locked(self) -> None:
        if not self._open_samples:
            self._status = "idle"
            self._message = "未采集到张开手掌样本，标定已取消。"
            return
        self._result = _fit_from_samples(
            self._open_samples,
            self._pinch_samples,
            self._robot_segs,
            self._robot_reach,
        )
        self._status = "review"
        self._message = "标定计算完成！点击“应用并保存”立即生效（自动备份原配置）。"

    def action(self, name: str, hardware=None) -> dict:
        with self._lock:
            if name == "start":
                if hardware is not None and hardware.read().get("status") == "controlling":
                    raise ValueError("请先停止实物控制后再开始标定")
                self._status = "ready"
                self._step_index = 0
                self._open_samples = []
                self._pinch_samples = {}
                self._result = None
                self._backup_name = None
                step = STEPS[0]
                self._message = f"请摆好姿势：{step['prompt']}，然后点击“采集本步”。"
            elif name == "capture":
                if self._status != "ready":
                    raise ValueError("当前不在待采集状态")
                step = STEPS[self._step_index]
                if step["key"] == "open_hand":
                    self._open_samples = []
                else:
                    self._pinch_samples[step["key"]] = []
                self._status = "capturing"
                self._message = f"正在采集 {step['title']}，请保持姿势稳定…"
            elif name == "skip":
                if self._status not in ("ready", "capturing"):
                    raise ValueError("当前无法跳过")
                if self._step_index == 0:
                    raise ValueError("第 1 步（五指张开）为必填步骤，不可跳过")
                self._advance_locked()
            elif name == "apply":
                if self._status != "review" or self._result is None:
                    raise ValueError("尚无待应用的标定结果")
                if hardware is not None and hardware.read().get("status") == "controlling":
                    raise ValueError("请先停止实物控制后再应用标定")
                bak = _save_retarget_yaml(self.config_path, self._result)
                self._backup_name = bak.name
                self._reload_pending = True
                self._status = "applied"
                self._message = f"已写入 {self.config_path.name} 并实时热更新生效！（备份：{bak.name}）"
            elif name == "cancel":
                self._status = "idle"
                self._step_index = 0
                self._open_samples = []
                self._pinch_samples = {}
                self._result = None
                self._message = "标定已取消。"
            else:
                raise ValueError(f"Unknown calibration action: {name}")
        return self.read()

    def consume_reload_request(self) -> bool:
        with self._lock:
            if not self._reload_pending:
                return False
            self._reload_pending = False
            return True
