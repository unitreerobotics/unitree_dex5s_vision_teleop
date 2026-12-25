"""Lightweight Three.js-backed 3D robot hand simulation using Pinocchio FK.

Serves raw URDF STL meshes once via HTTP and streams compact per-frame link
poses (`[x, y, z, qx, qy, qz, qw]`) in `/api/state` for native browser Three.js
PBR rendering (matte black rubber silicone + medium-gloss silver-gray metal).
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def _parse_origin(origin_el) -> Tuple[List[float], List[float]]:
    """Return (xyz, xyzw_quat) for a URDF <origin> element."""
    if origin_el is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
    xyz = [float(v) for v in origin_el.attrib.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in origin_el.attrib.get("rpy", "0 0 0").split()]
    xyzw = Rotation.from_euler("xyz", rpy).as_quat().tolist()
    return xyz, [float(v) for v in xyzw]


def parse_urdf_visuals(urdf_path: Path) -> List[dict]:
    """Parse visual STL meshes from URDF with silicone/metal classification."""
    urdf_path = Path(urdf_path).resolve()
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    items: List[dict] = []

    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        for visual in link.findall("visual"):
            mesh_el = visual.find("geometry/mesh")
            if mesh_el is None:
                continue
            filename = mesh_el.attrib.get("filename", "")
            if not filename:
                continue
            mesh_path = (urdf_path.parent / filename).resolve()
            if not mesh_path.is_file():
                continue
            scale_attr = mesh_el.attrib.get("scale")
            scale = [float(v) for v in scale_attr.split()] if scale_attr else [1.0, 1.0, 1.0]
            origin_pos, origin_quat = _parse_origin(visual.find("origin"))
            is_silicone = "silicone" in link_name.lower() or "silicone" in mesh_path.name.lower()
            items.append(
                {
                    "id": len(items),
                    "link": link_name,
                    "path": mesh_path,
                    "is_silicone": is_silicone,
                    "scale": scale,
                    "origin_pos": origin_pos,
                    "origin_quat": origin_quat,
                }
            )
    return items


class ThreeSimulation:
    """Headless Pinocchio FK backend streaming link poses to the browser Three.js canvas."""

    def __init__(self, config: Path, hand: str) -> None:
        from retarget import Retargeter

        self.config_path = Path(config)
        self.hand = hand
        self.retargeter = Retargeter.from_yaml(str(config), hand)
        self.last_qpos: Optional[np.ndarray] = None

        self._wrist_lock_mu = threading.Lock()
        self._wrist_locked = True
        self._pose_mu = threading.Lock()

        robot = self.retargeter.optimizer.robot
        raw_items = parse_urdf_visuals(Path(robot.urdf_path))
        self._mesh_items: List[dict] = []
        self._mesh_bytes: List[bytes] = []
        self._link_ids: List[int] = []
        for item in raw_items:
            try:
                lid = robot.get_link_index(item["link"])
            except Exception:
                continue
            idx = len(self._mesh_items)
            self._mesh_items.append(
                {
                    "id": idx,
                    "link": item["link"],
                    "is_silicone": item["is_silicone"],
                    "scale": item["scale"],
                    "origin_pos": item["origin_pos"],
                    "origin_quat": item["origin_quat"],
                }
            )
            self._mesh_bytes.append(item["path"].read_bytes())
            self._link_ids.append(int(lid))

        # Pose indices are only meaningful for this ordered set of visuals.
        digest = sha256(robot.urdf_path.read_bytes())
        for data in self._mesh_bytes:
            digest.update(sha256(data).digest())
        self.scene_id = f"{hand}-{digest.hexdigest()[:16]}"
        for item in self._mesh_items:
            item["url"] = f"/api/sim/mesh/{self.scene_id}/{item['id']}"

        self._latest_poses: List[List[float]] = []
        self._latest_hand_quat: List[float] = [0.0, 0.0, 0.0, 1.0]
        self._apply_neutral_pose()

    def scene_spec(self) -> dict:
        return {
            "renderer": "three",
            "scene_id": self.scene_id,
            "hand": self.hand,
            "meshes": self._mesh_items,
        }

    def mesh_bytes(self, mesh_id: int) -> Optional[bytes]:
        if 0 <= mesh_id < len(self._mesh_bytes):
            return self._mesh_bytes[mesh_id]
        return None

    def latest_three_state(self) -> dict:
        with self._pose_mu:
            return {
                "scene_id": self.scene_id,
                "poses": self._latest_poses,
                "hand_quat": self._latest_hand_quat,
            }

    def _apply_neutral_pose(self) -> None:
        opt = self.retargeter.optimizer
        robot = opt.robot
        qpos = opt.neutral_qpos.copy() if opt.neutral_qpos is not None else np.zeros(robot.model.nq)
        self._compute_poses(qpos, points=None)

    def reload_retargeter(self) -> None:
        from retarget import Retargeter

        self.retargeter = Retargeter.from_yaml(str(self.config_path), self.hand)

    def set_wrist_lock(self, locked: bool) -> None:
        with self._wrist_lock_mu:
            self._wrist_locked = bool(locked)

    def get_wrist_lock(self) -> bool:
        with self._wrist_lock_mu:
            return self._wrist_locked

    def _compute_hand_quat_xyzw(self, points: Optional[np.ndarray]) -> List[float]:
        if self.get_wrist_lock() or points is None:
            return [0.0, 0.0, 0.0, 1.0]
        pts = np.asarray(points, dtype=np.float64)
        pts = pts - pts[0:1]
        y_up = pts[9]
        ny = np.linalg.norm(y_up)
        if ny < 1e-6:
            return [0.0, 0.0, 0.0, 1.0]
        y_up = y_up / ny
        lat = pts[5] - pts[17]
        lat = lat - np.dot(lat, y_up) * y_up
        nx = np.linalg.norm(lat)
        if nx < 1e-6:
            return [0.0, 0.0, 0.0, 1.0]
        lat = lat / nx
        z_norm = np.cross(lat, y_up)
        # Camera frame (+X right, +Y down, +Z away) -> Robot world (+X toward cam, +Y right, +Z up)
        M = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        R_human = np.column_stack([lat, y_up, z_norm])
        # Palm facing camera: for right hand, index(5) is to the right (+X) of pinky(17).
        lat0 = np.array([1.0, 0.0, 0.0]) if self.hand == "right" else np.array([-1.0, 0.0, 0.0])
        up0 = np.array([0.0, -1.0, 0.0])
        R_neutral = np.column_stack([lat0, up0, np.cross(lat0, up0)])
        R_delta = M @ (R_human @ R_neutral.T) @ M.T
        xyzw = Rotation.from_matrix(R_delta).as_quat()
        if not np.isfinite(xyzw).all():
            return [0.0, 0.0, 0.0, 1.0]
        return [round(float(v), 5) for v in xyzw]

    def _compute_poses(self, qpos: np.ndarray, points: Optional[np.ndarray]) -> None:
        robot = self.retargeter.optimizer.robot
        robot.compute_forward_kinematics(qpos)
        poses: List[List[float]] = []
        for lid in self._link_ids:
            T = robot.get_link_pose(lid)
            p = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            poses.append(
                [
                    round(float(p[0]), 5),
                    round(float(p[1]), 5),
                    round(float(p[2]), 5),
                    round(float(q[0]), 5),
                    round(float(q[1]), 5),
                    round(float(q[2]), 5),
                    round(float(q[3]), 5),
                ]
            )
        hand_quat = self._compute_hand_quat_xyzw(points)
        with self._pose_mu:
            self._latest_poses = poses
            self._latest_hand_quat = hand_quat

    def process(self, frame: dict, calibration=None) -> dict:
        start = time.perf_counter()
        if calibration is not None and calibration.consume_reload_request():
            self.reload_retargeter()
        hand = next((h for h in frame["hands"] if h["side"] == self.hand), None)
        if hand is not None:
            pts = np.asarray(hand["points"])
            if np.allclose(pts, 0):
                hand = None
            else:
                if calibration is not None:
                    calibration.observe(pts)
                self.last_qpos = self.retargeter.retarget(pts)
                self._compute_poses(self.last_qpos, pts)
        else:
            if self.get_wrist_lock():
                with self._pose_mu:
                    self._latest_hand_quat = [0.0, 0.0, 0.0, 1.0]
            if calibration is not None:
                calibration.observe(None)

        result = dict(frame)
        result.update(
            status="live" if hand else "no_hand",
            selected_hand=self.hand,
            simulation=None,
            three_sim=self.latest_three_state(),
            processing_ms=round((time.perf_counter() - start) * 1000, 1),
            qpos=None if self.last_qpos is None else self.last_qpos.tolist(),
        )
        return result

    def close(self) -> None:
        pass
