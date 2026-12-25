"""Viser-based interactive 3D robot hand simulation with PBR materials.

Renders the Dex5-S URDF directly in the browser via Viser (Three.js WebGL):
  - Silicone parts (`*silicone*`): matte black rubber PBR
  - Other structural parts: medium-gloss silver-gray metal PBR
Supports real-time atomic FK updates and optional wrist-orientation lock/unlock.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import viser


SILICONE_MATERIAL = trimesh.visual.material.PBRMaterial(
    name="black_rubber_silicone",
    baseColorFactor=[26, 28, 30, 255],
    metallicFactor=0.04,
    roughnessFactor=0.84,
)

METAL_MATERIAL = trimesh.visual.material.PBRMaterial(
    name="silver_gray_metal",
    baseColorFactor=[188, 194, 202, 255],
    metallicFactor=0.78,
    roughnessFactor=0.34,
)


def _rotmat_to_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    xyzw = Rotation.from_matrix(R).as_quat()
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


def _parse_origin(origin_el) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if origin_el is None:
        return T
    xyz = [float(v) for v in origin_el.attrib.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in origin_el.attrib.get("rpy", "0 0 0").split()]
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def load_urdf_visual_meshes(urdf_path: Path) -> List[Tuple[str, trimesh.Trimesh]]:
    """Parse visual STL meshes from URDF and assign black-rubber / silver-metal PBR materials."""
    urdf_path = Path(urdf_path).resolve()
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    meshes: List[Tuple[str, trimesh.Trimesh]] = []

    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        for vis_idx, visual in enumerate(link.findall("visual")):
            mesh_el = visual.find("geometry/mesh")
            if mesh_el is None:
                continue
            filename = mesh_el.attrib.get("filename", "")
            if not filename:
                continue
            mesh_path = (urdf_path.parent / filename).resolve()
            if not mesh_path.is_file():
                continue
            loaded = trimesh.load(str(mesh_path), force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = loaded.dump(concatenate=True)
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0:
                continue

            scale_attr = mesh_el.attrib.get("scale")
            if scale_attr:
                scale = np.array([float(v) for v in scale_attr.split()], dtype=np.float64)
                loaded.apply_scale(scale)

            T_vis = _parse_origin(visual.find("origin"))
            if not np.allclose(T_vis, np.eye(4)):
                loaded.apply_transform(T_vis)

            is_silicone = "silicone" in link_name.lower() or "silicone" in mesh_path.name.lower()
            mat = SILICONE_MATERIAL if is_silicone else METAL_MATERIAL
            loaded.visual = trimesh.visual.TextureVisuals(material=mat)
            meshes.append((link_name, loaded))
    return meshes


class ViserSimulation:
    """Drop-in replacement for MuJoCo Simulation using Viser WebGL + Pinocchio FK."""

    def __init__(self, config: Path, hand: str, host: str = "127.0.0.1", port: int = 8091) -> None:
        from retarget import Retargeter

        self.config_path = Path(config)
        self.hand = hand
        self.retargeter = Retargeter.from_yaml(str(config), hand)
        self.last_qpos: Optional[np.ndarray] = None

        self._wrist_lock_mu = threading.Lock()
        self._wrist_locked = True

        self.server = viser.ViserServer(host=host, port=port, verbose=False)
        self.port = int(self.server.get_port())
        self.server.gui.configure_theme(
            dark_mode=True,
            show_logo=False,
            show_share_button=False,
        )
        self.server.scene.configure_environment_map(
            hdri="studio",
            background=False,
            environment_intensity=1.15,
        )
        self.server.scene.add_grid(
            "/grid",
            width=0.6,
            height=0.6,
            cell_size=0.05,
            plane="xy",
            position=(0.0, 0.0, -0.02),
            cell_color=(42, 54, 66),
            section_color=(64, 84, 102),
        )
        # Match MuJoCo camera viewpoint: +X looking toward -X, +Z up, +Y screen-right.
        self.server.initial_camera.position = (0.36, 0.0, 0.16)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.07)
        self.server.initial_camera.up = (0.0, 0.0, 1.0)
        self.server.initial_camera.fov = np.deg2rad(42.0)

        self._hand_frame = self.server.scene.add_frame("/hand", show_axes=False)
        self._link_handles: List[Tuple[int, object]] = []
        self._load_meshes()
        self._apply_neutral_pose()

    def _load_meshes(self) -> None:
        robot = self.retargeter.optimizer.robot
        urdf_path = Path(robot.urdf_path)
        visual_meshes = load_urdf_visual_meshes(urdf_path)
        link_counts: Dict[str, int] = {}
        for link_name, mesh in visual_meshes:
            try:
                lid = robot.get_link_index(link_name)
            except Exception:
                continue
            idx = link_counts.get(link_name, 0)
            link_counts[link_name] = idx + 1
            safe_name = link_name.replace(" ", "_")
            node = f"/hand/{safe_name}" if idx == 0 else f"/hand/{safe_name}_{idx}"
            handle = self.server.scene.add_mesh_trimesh(node, mesh)
            self._link_handles.append((lid, handle))

    def _apply_neutral_pose(self) -> None:
        opt = self.retargeter.optimizer
        robot = opt.robot
        qpos = opt.neutral_qpos.copy() if opt.neutral_qpos is not None else np.zeros(robot.model.nq)
        self._update_scene_fk(qpos, points=None)

    def reload_retargeter(self) -> None:
        from retarget import Retargeter

        self.retargeter = Retargeter.from_yaml(str(self.config_path), self.hand)

    def set_wrist_lock(self, locked: bool) -> None:
        with self._wrist_lock_mu:
            self._wrist_locked = bool(locked)

    def get_wrist_lock(self) -> bool:
        with self._wrist_lock_mu:
            return self._wrist_locked

    def _compute_hand_root_wxyz(self, points: Optional[np.ndarray]) -> Tuple[float, float, float, float]:
        if self.get_wrist_lock() or points is None:
            return (1.0, 0.0, 0.0, 0.0)
        pts = np.asarray(points, dtype=np.float64)
        pts = pts - pts[0:1]
        y_up = pts[9]
        ny = np.linalg.norm(y_up)
        if ny < 1e-6:
            return (1.0, 0.0, 0.0, 0.0)
        y_up = y_up / ny
        lat = pts[5] - pts[17]
        lat = lat - np.dot(lat, y_up) * y_up
        nx = np.linalg.norm(lat)
        if nx < 1e-6:
            return (1.0, 0.0, 0.0, 0.0)
        lat = lat / nx
        z_norm = np.cross(lat, y_up)
        # Camera frame (+X right, +Y down, +Z away) -> Viser world (+X toward cam, +Y right, +Z up)
        M = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        R_human = np.column_stack([lat, y_up, z_norm])
        lat0 = np.array([-1.0, 0.0, 0.0]) if self.hand == "right" else np.array([1.0, 0.0, 0.0])
        up0 = np.array([0.0, -1.0, 0.0])
        R_neutral = np.column_stack([lat0, up0, np.cross(lat0, up0)])
        R_delta = M @ (R_human @ R_neutral.T) @ M.T
        wxyz = _rotmat_to_wxyz(R_delta)
        return wxyz if np.isfinite(wxyz).all() else (1.0, 0.0, 0.0, 0.0)

    def _update_scene_fk(self, qpos: np.ndarray, points: Optional[np.ndarray]) -> None:
        robot = self.retargeter.optimizer.robot
        robot.compute_forward_kinematics(qpos)
        root_wxyz = self._compute_hand_root_wxyz(points)
        with self.server.atomic():
            self._hand_frame.wxyz = root_wxyz
            for lid, handle in self._link_handles:
                pose = robot.get_link_pose(lid)
                handle.position = tuple(float(v) for v in pose[:3, 3])
                handle.wxyz = _rotmat_to_wxyz(pose[:3, :3])

    def process(self, frame: dict, calibration=None) -> dict:
        start = time.perf_counter()
        if calibration is not None and calibration.consume_reload_request():
            self.reload_retargeter()
        hand = next((h for h in frame["hands"] if h["side"] == self.hand), None)
        points = None
        if hand is not None:
            pts = np.asarray(hand["points"])
            if np.allclose(pts, 0):
                hand = None
            else:
                points = pts
                if calibration is not None:
                    calibration.observe(points)
                self.last_qpos = self.retargeter.retarget(points)
                self._update_scene_fk(self.last_qpos, points)
        else:
            if self.get_wrist_lock() and self.last_qpos is not None:
                self._hand_frame.wxyz = (1.0, 0.0, 0.0, 0.0)
            if calibration is not None:
                calibration.observe(None)

        result = dict(frame)
        result.update(
            status="live" if hand else "no_hand",
            selected_hand=self.hand,
            simulation=None,
            viser_port=self.port,
            processing_ms=round((time.perf_counter() - start) * 1000, 1),
            qpos=None if self.last_qpos is None else self.last_qpos.tolist(),
        )
        return result

    def close(self) -> None:
        self.server.stop()
