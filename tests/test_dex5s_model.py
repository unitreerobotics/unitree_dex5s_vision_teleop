"""Verification tests for Unitree Dex5S URDF + MuJoCo + Lonicera SDK (left & right)."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin
import pytest

ROOT = Path(__file__).resolve().parents[1]

from retarget import Retargeter
from hardware.drivers_dex5s import (
    dex5s_model_options,
    DEX5S_MODEL_MOTOR_JOINT_ORDER,
    DEX5S_LARGE_MOTOR_INDICES,
)
from showcase.renderers.mujoco_output import (
    ROBOT_HAND_CONFIGS,
    apply_qpos_to_mujoco,
    map_retarget_qpos,
    validate_mujoco_actuator_mapping,
)


@pytest.mark.parametrize("side", ["right", "left"])
def test_dex5s_urdf_and_mjcf_kinematics_match(side):
    cfg = ROBOT_HAND_CONFIGS["unitree_dex5s"]
    mj_model = mujoco.MjModel.from_xml_path(cfg["model_path"](side))
    mj_data = mujoco.MjData(mj_model)
    actuator_joints = validate_mujoco_actuator_mapping(mj_model, cfg)
    assert len(actuator_joints) == 22

    urdf_path = ROOT / f"assets/robots/unitree_dex5s/dex5s_{side}_urdf.urdf"
    pin_model = pin.buildModelFromUrdf(str(urdf_path))
    pin_data = pin_model.createData()
    pin_joints = [n for i, n in enumerate(pin_model.names) if pin_model.nqs[i] > 0]
    assert len(pin_joints) == 22
    assert set(pin_joints) == set(actuator_joints)

    rng = np.random.default_rng(1120)
    lo, hi = pin_model.lowerPositionLimit, pin_model.upperPositionLimit
    for trial in range(5):
        q_pin = np.zeros(22) if trial == 0 else rng.uniform(lo, hi)
        pin.forwardKinematics(pin_model, pin_data, q_pin)
        pin.updateFramePlacements(pin_model, pin_data)

        q_mj = map_retarget_qpos(q_pin, cfg, pin_joints)
        mj_data.qpos[:] = q_mj
        mujoco.mj_forward(mj_model, mj_data)

        for sid in range(mj_model.nsite):
            sname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_SITE, sid)
            lname = sname.replace("_reference_site", "_reference_link")
            fid = pin_model.getFrameId(lname, pin.BODY)
            err = np.linalg.norm(pin_data.oMf[fid].translation - mj_data.site_xpos[sid])
            assert err < 1e-5, f"[{side}] Site {sname} mismatch: {err}"


@pytest.mark.parametrize("side", ["right", "left"])
def test_dex5s_retarget_and_mujoco_step(side):
    retarget_yaml = ROOT / "config/retarget.yaml"
    retargeter = Retargeter.from_yaml(str(retarget_yaml), side)
    assert retargeter.config["robot"]["type"] == "unitree_dex5s"

    cfg = ROBOT_HAND_CONFIGS["unitree_dex5s"]
    mj_model = mujoco.MjModel.from_xml_path(cfg["model_path"](side))
    mj_data = mujoco.MjData(mj_model)

    points = np.zeros((21, 3), dtype=np.float64)
    for finger in range(5):
        for joint in range(4):
            points[1 + finger * 4 + joint] = [
                (finger - 2) * 0.023,
                -0.025 - joint * 0.025,
                0.01 * joint,
            ]
    points[1:5, 0] -= np.arange(4) * 0.009
    if side == "left":
        points[:, 0] *= -1

    qpos = retargeter.retarget(points)
    assert qpos.shape == (22,)
    assert np.isfinite(qpos).all()

    limits = retargeter.optimizer.robot.joint_limits
    assert np.all(qpos >= limits[:, 0] - 1e-5)
    assert np.all(qpos <= limits[:, 1] + 1e-5)

    apply_qpos_to_mujoco(
        mj_model,
        mj_data,
        qpos,
        cfg,
        retargeter.optimizer.robot.dof_joint_names,
    )
    assert np.isfinite(mj_data.qpos).all()


@pytest.mark.parametrize("side", ["right", "left"])
def test_dex5s_driver_matches_bridge_device_mapping(side):
    import os
    bridge_dir = os.environ.get("DEX5_BRIDGE_DIR")
    mapping_path = Path(bridge_dir) / "bin/config/device_mapping.json" if bridge_dir else None
    if not mapping_path or not mapping_path.is_file():
        pytest.skip("External Dex5-S bridge not configured (set DEX5_BRIDGE_DIR)")
    device_mapping = json.loads(mapping_path.read_text())
    dev = next(d for d in device_mapping["devices"] if d["hand_type"] == side)

    urdf_path = ROOT / f"assets/robots/unitree_dex5s/dex5s_{side}_urdf.urdf"
    pin_model = pin.buildModelFromUrdf(str(urdf_path))
    pin_joints = [n for i, n in enumerate(pin_model.names) if pin_model.nqs[i] > 0]
    urdf_limits = {
        name: (float(lo), float(hi))
        for name, lo, hi in zip(
            pin_joints, pin_model.lowerPositionLimit, pin_model.upperPositionLimit
        )
    }

    options = dex5s_model_options(side)
    limits_table = options["joint_limits"]
    assert len(DEX5S_MODEL_MOTOR_JOINT_ORDER) == 22
    for idx, stripped_name in enumerate(DEX5S_MODEL_MOTOR_JOINT_ORDER):
        full_name = f"{side}_{stripped_name}"
        assert full_name in urdf_limits, f"Missing {full_name} in {side} URDF"
        drv_lo, drv_hi = limits_table[stripped_name]
        sdk_lo = float(dev["min_pos_limits"][idx])
        sdk_hi = float(dev["max_pos_limits"][idx])
        urdf_lo, urdf_hi = urdf_limits[full_name]
        if full_name in options["dds_reversed_joints"]:
            assert side == "left" and idx == 19
            np.testing.assert_allclose([sdk_lo, sdk_hi], [-0.175, 1.57])
            # The URDF endpoint +0.17 is 0.005 rad inside the SDK range.
            assert sdk_lo <= -drv_hi < -drv_lo <= sdk_hi
        else:
            np.testing.assert_allclose([drv_lo, drv_hi], [sdk_lo, sdk_hi], atol=1e-6)
        np.testing.assert_allclose([drv_lo, drv_hi], [urdf_lo, urdf_hi], atol=1e-6)

    large_from_sdk = tuple(
        i for i, r in enumerate(dev["reduction_factors"]) if abs(r - 332.30736) < 1.0
    )
    assert large_from_sdk == DEX5S_LARGE_MOTOR_INDICES


def test_dex5s_mirrored_input_and_fingertip_tracking():
    retarget_yaml = ROOT / "config/retarget.yaml"
    ret_r = Retargeter.from_yaml(str(retarget_yaml), "right")
    ret_l = Retargeter.from_yaml(str(retarget_yaml), "left")

    pts_r = np.zeros((21, 3), dtype=np.float64)
    for finger in range(5):
        for joint in range(4):
            pts_r[1 + finger * 4 + joint] = [
                (finger - 2) * 0.023,
                -0.025 - joint * 0.025,
                0.005 * joint,
            ]
    pts_r[1:5, 0] -= np.arange(4) * 0.009
    for finger in range(1, 5):
        pts_r[1 + finger * 4 + 2] += [0, 0.03, 0.03]
        pts_r[1 + finger * 4 + 3] += [0, 0.05, 0.015]
    pts_l = pts_r.copy()
    pts_l[:, 0] *= -1

    qr, vr = ret_r.retarget_verbose(pts_r, apply_filter=False)
    ql, vl = ret_l.retarget_verbose(pts_l, apply_filter=False)

    mp_r_mir = vr["mediapipe_kp"].copy()
    mp_r_mir[:, 1] *= -1
    np.testing.assert_allclose(mp_r_mir, vl["mediapipe_kp"], atol=1e-6)

    idx_r = [ret_r.optimizer.robot.get_link_index(n) for n in ret_r.optimizer.task_link_names]
    idx_l = [ret_l.optimizer.robot.get_link_index(n) for n in ret_l.optimizer.task_link_names]
    tr = ret_r.optimizer.robot.compute_points_batch(qr, idx_r)
    tl = ret_l.optimizer.robot.compute_points_batch(ql, idx_l)
    tr[:, 1] *= -1
    # The two physical models have different MCP origins. Targets mirror
    # exactly above, while the solved tip positions should agree within 2 mm.
    assert np.max(np.linalg.norm(tr - tl, axis=1)) < 0.002


@pytest.mark.parametrize("finger", ["index", "middle", "ring", "little"])
def test_left_positive_yaw_moves_tip_toward_positive_palm_x(finger):
    from retarget.kinematics import Dex5Hand

    hand = Dex5Hand("left")
    name = f"left_{finger}-finger"
    yaw = hand.dof_joint_names.index(name + "_yaw_joint")
    palm = hand.get_link_index("left_palm_link")
    tip = hand.get_link_index(name + "_tip_reference_link")

    def lateral(q):
        angles = hand.neutral.copy()
        angles[yaw] = q
        hand.compute_forward_kinematics(angles)
        return hand.data.oMf[palm].actInv(hand.data.oMf[tip].translation)[0]

    # unitree_ros 743b282 uses local -Z. Symmetric angle limits alone
    # cannot catch a flipped axis. At 0.1 rad the tip moves about 8 mm.
    assert lateral(0.1) - lateral(0) > 0.007
    assert lateral(0) - lateral(-0.1) > 0.007
