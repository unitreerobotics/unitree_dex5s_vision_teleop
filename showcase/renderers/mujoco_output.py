"""MuJoCo model selection and retarget-output post-processing."""

import mujoco
import numpy as np

from retarget.kinematics import ASSETS, MODEL

ROBOT_HAND_CONFIGS = {
    MODEL: {
        "model_path": lambda side: str(ASSETS / f"dex5s_{side}_mujoco.xml"),
        "actuator_joint_names": lambda side: [
            f"{side}_thumb_pitch_joint",
            f"{side}_thumb_roll_joint",
            f"{side}_thumb_yaw1_joint",
            f"{side}_thumb_yaw2_joint",
            f"{side}_thumb_yaw3_joint",
            f"{side}_index-finger_roll1_joint",
            f"{side}_index-finger_yaw_joint",
            f"{side}_index-finger_roll2_joint",
            f"{side}_index-finger_roll3_joint",
            f"{side}_middle-finger_roll1_joint",
            f"{side}_middle-finger_yaw_joint",
            f"{side}_middle-finger_roll2_joint",
            f"{side}_middle-finger_roll3_joint",
            f"{side}_ring-finger_roll1_joint",
            f"{side}_ring-finger_yaw_joint",
            f"{side}_ring-finger_roll2_joint",
            f"{side}_ring-finger_roll3_joint",
            f"{side}_little-finger_pitch_joint",
            f"{side}_little-finger_roll1_joint",
            f"{side}_little-finger_yaw_joint",
            f"{side}_little-finger_roll2_joint",
            f"{side}_little-finger_roll3_joint",
        ],
    },
}


def map_retarget_qpos(qpos, hand_cfg, joint_names=None):
    """Map the 22 Pinocchio joint angles into MuJoCo actuator order."""
    if joint_names is None:
        raise ValueError("Actuator mapping requires joint names")
    names = [name.lower() for name in joint_names]
    angles = np.asarray(qpos)
    if (
        len(names) != 22
        or angles.shape != (len(names),)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected one angle per unique joint name")
    side = "left" if names[0].startswith("left_") else "right"
    by_name = dict(zip(names, angles))
    try:
        return np.array(
            [by_name[name] for name in hand_cfg["actuator_joint_names"](side)]
        )
    except KeyError as exc:
        raise ValueError(f"Missing actuator joint {exc}") from exc


def apply_qpos_to_mujoco(model, data, qpos, hand_cfg, joint_names=None):
    data.ctrl[:] = map_retarget_qpos(qpos, hand_cfg, joint_names).astype(np.float32)
    mujoco.mj_step(model, data, nstep=200)


def validate_mujoco_actuator_mapping(model, hand_cfg):
    actual = []
    for actuator in range(model.nu):
        if model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f"Expected a joint transmission at actuator {actuator}")
        joint = model.actuator_trnid[actuator, 0]
        actual.append(model.joint(joint).name)
    side = "left" if actual and actual[0].startswith("left_") else "right"
    if actual != hand_cfg["actuator_joint_names"](side):
        raise ValueError("Dex5-S actuator order differs from model XML")
    return actual
