"""Independent EMA state for left/right hand skeletons and camera translations."""

import math
import json
from pathlib import Path

import torch


class HandEMA:
    def __init__(self, alpha=0.5, reset_after=0.5):
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("EMA alpha must be in (0, 1]")
        if not math.isfinite(reset_after) or reset_after <= 0:
            raise ValueError("EMA reset interval must be positive and finite")
        self.alpha = alpha
        self.reset_after = reset_after
        self.state = {}
        self.config_checked_at = float('-inf')

    def refresh_config(self, path, timestamp):
        """Apply runtime alpha between frames, retaining both hands' history."""
        if not path or timestamp-self.config_checked_at < .1:
            return
        self.config_checked_at = timestamp
        try:
            alpha = json.loads(Path(path).read_text())['input']['ema_alpha']
            if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 < alpha <= 1:
                return
            self.alpha = float(alpha)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def expire(self, timestamp):
        self.state = {side: state for side, state in self.state.items()
                      if timestamp - state[0] <= self.reset_after}

    def update(self, joints, right, timestamp, translation=None):
        """Return smoothed FP32 tensors, or None for an invalid observation.

        Joints retain the model's canonical right-hand axes; consumers reflect
        left x exactly once. Translation is already in physical camera axes.
        Invalid observations never update the history or keep a track alive.
        """
        self.expire(timestamp)
        joints = joints.detach().float()
        if joints.shape != (21, 3) or not torch.isfinite(joints).all():
            return None
        if translation is not None:
            translation = translation.detach().float()
            if translation.shape != (3,) or not torch.isfinite(translation).all():
                return None
        side = bool(right)
        previous = self.state.get(side)
        if previous is not None:
            joints = self.alpha * joints + (1 - self.alpha) * previous[1]
            if translation is not None and previous[2] is not None:
                translation = self.alpha * translation + (1 - self.alpha) * previous[2]
        # Clone so later consumers or a reused model output cannot alter history.
        self.state[side] = (timestamp, joints.clone(),
                            None if translation is None else translation.clone())
        return joints, translation
