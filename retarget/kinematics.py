"""Dex5-S reference frames shared by IK, calibration and rendering."""

from pathlib import Path

import numpy as np
import pinocchio as pin

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MODEL = "unitree_dex5s"
ASSETS = Path(__file__).resolve().parents[1] / "assets" / "robots" / MODEL


class Dex5Hand:
    def __init__(self, side: str):
        self.urdf_path = ASSETS / f"dex5s_{side}_urdf.urdf"
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        self.data = self.model.createData()
        self.dof_joint_names = list(self.model.names)[1:]
        self.joint_limits = np.column_stack(
            (self.model.lowerPositionLimit, self.model.upperPositionLimit)
        )
        if self.model.nq != 22 or len(self.dof_joint_names) != 22:
            raise ValueError("Dex5-S requires 22 independent joints")

        def references(thumb, other):
            return [f"{side}_thumb_{thumb}_reference_link"] + [
                f"{side}_{digit}-finger_{other}_reference_link"
                for digit in ("index", "middle", "ring", "little")
            ]

        self.tips = references("tip", "tip")
        chains = [
            references("roll", "roll1"),
            references("yaw2", "roll2"),
            references("yaw3", "roll3"),
            self.tips,
        ]
        self.frames = [self.get_link_index(name) for row in chains for name in row]
        # Fixed palm reference, with the calibrated 6 mm shift in local Y.
        self.neutral = np.zeros(22)
        self.compute_forward_kinematics(self.neutral)
        palm = self.get_link_index(f"{side}_palm_reference_link")
        self.wrist = self.data.oMf[palm].act(np.array([0.0, -0.006, 0.0]))

    def get_link_index(self, name):
        idx = self.model.getFrameId(name, pin.BODY)
        if idx >= self.model.nframes:
            raise ValueError(f"Missing Dex5-S link {name}")
        return idx

    def compute_forward_kinematics(self, qpos):
        pin.forwardKinematics(self.model, self.data, qpos)
        pin.updateFramePlacements(self.model, self.data)

    def get_link_pose(self, link_id):
        return self.data.oMf[link_id].homogeneous

    def compute_points_batch(self, qpos, indices):
        self.compute_forward_kinematics(qpos)
        return np.array([self.data.oMf[i].translation for i in indices])

    def measurements(self):
        """Return four lengths per finger and index reach in metres."""
        points = self.compute_points_batch(self.neutral, self.frames).reshape(4, 5, 3)
        spans = np.diff(points - self.wrist, axis=0, prepend=0.0)
        lengths = np.linalg.norm(spans, axis=2).T
        return dict(zip(FINGERS, lengths)), float(
            np.linalg.norm(points[-1, 1] - self.wrist)
        )

    def sample(self, qpos):
        """PIP, DIP and tips in cm, with their world-aligned translation Jacobians."""
        pin.computeJointJacobians(self.model, self.data, qpos)
        positions = np.empty((15, 3))
        jac = np.empty((15, 3, 22))
        for row, frame in enumerate(self.frames[5:]):
            pose = pin.updateFramePlacement(self.model, self.data, frame)
            positions[row] = pose.translation
            jac[row] = (
                pose.rotation
                @ pin.getFrameJacobian(self.model, self.data, frame, pin.LOCAL)[:3]
            )
        return positions * 100, jac * 100
