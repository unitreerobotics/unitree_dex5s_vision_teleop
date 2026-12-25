"""Stateful conversion of 21 vision landmarks to 22 Dex5-S joint angles."""

from pathlib import Path

import yaml

from .kinematics import MODEL
from .solver import PoseSolver
from .targets import LandmarkMapper


class Retargeter:
    def __init__(self, config: dict, hand_side: str = "right"):
        self.config = config
        self.hand_side = hand_side.lower()
        if self.hand_side not in ("left", "right"):
            raise ValueError("hand_side must be left or right")
        if config["robot"]["type"] != MODEL:
            raise ValueError(f"Only {MODEL} is supported")
        overrides = config["robot"].keys() - {"type"}
        if overrides:
            raise ValueError(f"Unsupported robot overrides: {sorted(overrides)}")
        mode = config.get("optimizer", {}).get("type")
        if mode not in (None, "AdaptiveOptimizerAnalytical"):
            raise ValueError(f"Unsupported optimizer type {mode}")
        settings = config.get("retarget", {})
        if (settings.get("link_contact") or {}).get("enabled"):
            raise ValueError("Dex5-S supports fingertip contact only")
        for field in ("clamp_joint_lower", "thumb_correction", "project_tip_dir"):
            if settings.get(field):
                raise ValueError(f"Unsupported Dex5-S setting: {field}")
        self.mapper = LandmarkMapper(settings, self.hand_side)
        self.optimizer = PoseSolver(settings, self.hand_side)
        self.alpha = settings.get("lp_alpha", 0.2)
        if not 0 < self.alpha <= 1:
            raise ValueError("lp_alpha must be in (0, 1]")
        self.filtered = None

    @classmethod
    def from_yaml(cls, yaml_path, hand_side="right"):
        return cls(
            yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")), hand_side
        )

    def measurements(self):
        return self.optimizer.robot.measurements()

    def reset(self):
        self.filtered = None
        self.optimizer.previous = None

    def _step(self, points, apply_filter):
        local = self.mapper.transform(points)
        target = self.mapper.build(local)
        raw = self.optimizer.solve(target)
        output = raw
        if apply_filter:
            if self.filtered is not None:
                output = self.filtered + self.alpha * (raw - self.filtered)
            self.filtered = output.copy()
        return output, raw, local, target

    def retarget(self, raw_keypoints, apply_filter=True):
        return self._step(raw_keypoints, apply_filter)[0]

    def retarget_verbose(self, raw_keypoints, apply_filter=True):
        output, raw, local, target = self._step(raw_keypoints, apply_filter)
        return output, {
            "mediapipe_kp": local,
            "qpos_unfiltered": raw.copy(),
            "qpos": output.copy(),
            "cost": self.optimizer.evaluate(raw.astype(float), target, damped=False)[0],
            "pinch_alphas": target.pinch,
        }
