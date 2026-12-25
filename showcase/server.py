"""Local Dex5-S vision console. Run with python -m showcase.server."""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parent



def validate_frame(payload):
    """Validate a synchronized camera/skeleton frame without loading IK or MuJoCo."""
    if not isinstance(payload, dict):
        raise ValueError('Frame must be an object')
    frame_id = int(payload['frame_id'])
    camera = payload['camera']
    if not isinstance(camera, str) or len(camera) > 8_000_000:
        raise ValueError('Invalid JPEG')
    encoded = base64.b64decode(camera, validate=True)
    if not encoded.startswith(b'\xff\xd8'):
        raise ValueError('Camera must be a JPEG')
    hands = []
    for hand in payload.get('hands', []):
        side = hand['side']
        points = np.asarray(hand['points'], dtype=float)
        if side not in ('left', 'right') or points.shape != (21, 3):
            raise ValueError('Expected left/right hand with 21 3D landmarks')
        if not np.isfinite(points).all() or np.max(np.abs(points)) > 10:
            raise ValueError('Expected finite keypoints in metres')
        points -= points[0].copy()
        hands.append({'side': side, 'points': points.tolist()})
    alpha = payload.get('ema_alpha')
    if alpha is not None and (type(alpha) not in (int, float) or not 0 < alpha <= 1):
        raise ValueError('Invalid EMA alpha')
    threshold = payload.get('confidence_threshold')
    if threshold is not None and (type(threshold) not in (int, float) or not 0 < threshold <= 1):
        raise ValueError('Invalid confidence threshold')
    input_camera = payload.get('input_camera')
    revision = payload.get('input_camera_revision')
    if input_camera is not None and (not isinstance(input_camera, str) or not re.fullmatch(r'(?:/dev/video)?\d{1,5}', input_camera)):
        raise ValueError('Invalid camera identity')
    if revision is not None and (not isinstance(revision, str) or len(revision) > 128):
        raise ValueError('Invalid camera revision')
    return {'frame_id': frame_id, 'camera': camera, 'hands': hands, 'ema_alpha': alpha,
            'confidence_threshold': threshold,
            'input_camera': input_camera, 'input_camera_revision': revision,
            'received_at': time.monotonic()}


class FrameStore:
    def __init__(self):
        self.pending = queue.Queue(maxsize=1)
        self.snapshot = {'status': 'waiting', 'hands': [], 'frame_id': None}
        self.lock = threading.Lock()

    def submit(self, frame):
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        try:
            self.pending.put_nowait(frame)
        except queue.Full:
            pass

    def publish(self, frame):
        with self.lock:
            self.snapshot = frame

    def read(self):
        with self.lock:
            result = dict(self.snapshot)
        if 'received_at' in result:
            result['age_ms'] = round((time.monotonic() - result.pop('received_at')) * 1000)
            if result['age_ms'] > 1500:
                result['status'] = 'stale'
        return result


def make_handler(store, hardware=None, cameras=None, calibration=None, simulation=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, code, content, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == '/':
                self.respond(200, (ROOT / 'static/index.html').read_bytes(), 'text/html; charset=utf-8')
            elif self.path == '/unitree-logo.svg':
                self.respond(200, (ROOT / 'static/unitree-logo.svg').read_bytes(), 'image/svg+xml')
            elif self.path.startswith('/js/') and '/' not in self.path[4:] and self.path.endswith('.js'):
                js_file = ROOT / 'static/js' / self.path[4:]
                if js_file.is_file():
                    self.respond(200, js_file.read_bytes(), 'application/javascript; charset=utf-8')
                else:
                    self.respond(404, b'Not found', 'text/plain')
            elif self.path == '/api/sim/scene' and simulation is not None and hasattr(simulation, 'scene_spec'):
                self.respond(200, json.dumps(simulation.scene_spec()).encode(), 'application/json')
            elif self.path.startswith('/api/sim/mesh/') and simulation is not None and hasattr(simulation, 'mesh_bytes'):
                try:
                    scene_id, mesh_id = self.path.removeprefix('/api/sim/mesh/').split('/')
                    data = simulation.mesh_bytes(int(mesh_id)) if scene_id == simulation.scene_id else None
                except ValueError:
                    data = None
                if data is not None:
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/octet-stream')
                    self.send_header('Cache-Control', 'public, max-age=3600')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.respond(404, b'Not found', 'text/plain')
            elif self.path == '/api/state':
                state = store.read()
                if hardware is not None:
                    state['hardware'] = hardware.read()
                if cameras is not None:
                    state['input'] = cameras.read()
                    state['ema'] = cameras.ema()
                    state['ema']['applied_alpha'] = state.get('ema_alpha') if state.get('age_ms', 9999) < 1500 else None
                    state['confidence'] = cameras.confidence()
                    state['confidence']['applied_value'] = state.get('confidence_threshold') if state.get('age_ms', 9999) < 1500 else None
                if calibration is not None:
                    state['calibration'] = calibration.read()
                if simulation is not None:
                    state['sim_wrist_lock'] = simulation.get_wrist_lock()
                    if hasattr(simulation, 'latest_three_state'):
                        state['three_sim'] = simulation.latest_three_state()
                    elif getattr(simulation, 'port', None):
                        state['viser_port'] = simulation.port
                self.respond(200, json.dumps(state, allow_nan=False).encode(), 'application/json')
            elif self.path == '/api/cameras' and cameras is not None:
                self.respond(200, json.dumps(cameras.read(inventory=True), ensure_ascii=False).encode(), 'application/json')
            elif self.path == '/api/camera/brightness' and cameras is not None:
                self.respond(200, json.dumps(cameras.brightness(), ensure_ascii=False).encode(), 'application/json')
            elif self.path == '/api/camera/exposure' and cameras is not None:
                self.respond(200, json.dumps(cameras.exposure(), ensure_ascii=False).encode(), 'application/json')
            else:
                self.respond(404, b'Not found', 'text/plain')

        def control_hardware(self):
            if hardware is None:
                self.respond(409, b'Hardware unavailable', 'text/plain')
                return
            # JSON-only same-origin requests prevent browser forms from commanding hardware.
            origin = self.headers.get('Origin')
            host = self.headers.get('Host')
            if (origin and origin not in (f'http://{host}', f'https://{host}')) or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self.respond(403, b'Unsupported control request', 'text/plain')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Invalid control request size')
                self.connection.settimeout(5)
                payload = json.loads(self.rfile.read(length))
                action = payload['action']
                client = payload.get('client', '')
                if not isinstance(client, str) or len(client) > 128:
                    raise ValueError('Invalid client identifier')
                if action == 'connect':
                    hardware.connect()
                elif action == 'start':
                    if cameras is not None and cameras.read()['enabled'] and cameras.read()['status'] != 'ready':
                        raise ValueError('请等待相机画面恢复后再开始控制')
                    hardware.start(client)
                elif action == 'stop':
                    hardware.stop()
                elif action == 'disconnect':
                    hardware.disconnect()
                elif action == 'heartbeat':
                    hardware.heartbeat(client)
                else:
                    raise ValueError('Unknown hardware action')
                self.respond(200, json.dumps(hardware.read(), allow_nan=False).encode(), 'application/json')
            except (ValueError, KeyError, TypeError, TimeoutError) as exc:
                self.respond(409, json.dumps({'message': str(exc)}).encode(), 'application/json')

        def do_POST(self):
            if self.path in ('/api/camera', '/api/camera/brightness', '/api/camera/exposure', '/api/ema', '/api/confidence') and cameras is not None:
                origin = self.headers.get('Origin')
                host = self.headers.get('Host')
                if (origin and origin not in (f'http://{host}', f'https://{host}')) or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    self.respond(403, b'Unsupported camera request', 'text/plain')
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 1024:
                        raise ValueError('Invalid camera request size')
                    self.connection.settimeout(5)
                    payload = json.loads(self.rfile.read(length))
                    if self.path == '/api/confidence':
                        result = cameras.set_confidence(payload['value'])
                    elif self.path == '/api/ema':
                        result = cameras.set_ema(payload['strength'])
                    elif self.path == '/api/camera/exposure':
                        result = cameras.set_exposure(payload['camera'], payload.get('action','set'),
                            payload.get('value'), payload.get('enabled'))
                    elif self.path == '/api/camera/brightness':
                        action = payload.get('action', 'set')
                        if action not in ('set', 'reset'):
                            raise ValueError('Unknown brightness action')
                        result = cameras.set_brightness(payload['camera'],
                            payload['value'] if action == 'set' else None, action == 'reset')
                    else:
                        result = cameras.select(payload['camera'], hardware)
                    self.respond(200, json.dumps(result, ensure_ascii=False).encode(), 'application/json')
                except (ValueError, KeyError, TypeError, TimeoutError, OSError) as exc:
                    self.respond(409, json.dumps({'message': str(exc)}, ensure_ascii=False).encode(), 'application/json')
                return
            if self.path == '/api/sim/wrist_lock' and simulation is not None:
                origin = self.headers.get('Origin')
                host = self.headers.get('Host')
                if (origin and origin not in (f'http://{host}', f'https://{host}')) or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    self.respond(403, b'Unsupported simulation request', 'text/plain')
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 512:
                        raise ValueError('Invalid request size')
                    self.connection.settimeout(5)
                    payload = json.loads(self.rfile.read(length))
                    locked = bool(payload['locked'])
                    simulation.set_wrist_lock(locked)
                    self.respond(200, json.dumps({'locked': simulation.get_wrist_lock()}).encode(), 'application/json')
                except (ValueError, KeyError, TypeError, TimeoutError) as exc:
                    self.respond(409, json.dumps({'message': str(exc)}).encode(), 'application/json')
                return
            if self.path == '/api/calibration' and calibration is not None:
                origin = self.headers.get('Origin')
                host = self.headers.get('Host')
                if (origin and origin not in (f'http://{host}', f'https://{host}')) or self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    self.respond(403, b'Unsupported calibration request', 'text/plain')
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 1024:
                        raise ValueError('Invalid calibration request size')
                    self.connection.settimeout(5)
                    payload = json.loads(self.rfile.read(length))
                    result = calibration.action(payload['action'], hardware=hardware)
                    self.respond(200, json.dumps(result, ensure_ascii=False).encode(), 'application/json')
                except (ValueError, KeyError, TypeError, TimeoutError, OSError) as exc:
                    self.respond(409, json.dumps({'message': str(exc)}, ensure_ascii=False).encode(), 'application/json')
                return
            if self.path == '/api/hardware':
                self.control_hardware()
                return
            if self.path != '/api/frame':
                self.respond(404, b'Not found', 'text/plain')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 10_000_000:
                    raise ValueError('Invalid frame size')
                self.connection.settimeout(5)
                frame = validate_frame(json.loads(self.rfile.read(length)))
                store.submit(frame)
                self.respond(202, b'Accepted', 'text/plain')
            except (ValueError, KeyError, TypeError, TimeoutError) as exc:
                self.respond(400, str(exc).encode(), 'text/plain')
    return Handler


class Simulation:
    def __init__(self, config, hand, width, height):
        import cv2
        import mujoco
        from retarget import Retargeter
        from showcase.renderers.mujoco_output import (
            ROBOT_HAND_CONFIGS,
            apply_qpos_to_mujoco,
            validate_mujoco_actuator_mapping,
        )
        self.cv2, self.mj, self.apply = cv2, mujoco, apply_qpos_to_mujoco
        self.config_path = Path(config)
        self.retargeter = Retargeter.from_yaml(str(config), hand)
        self.hand = hand
        self.cfg = ROBOT_HAND_CONFIGS[self.retargeter.config['robot']['type']]
        self.model = mujoco.MjModel.from_xml_path(self.cfg['model_path'](hand))
        validate_mujoco_actuator_mapping(self.model, self.cfg)
        self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        camera_cfg = self.retargeter.config.get('render', {}).get('camera', {})
        self.camera.azimuth = camera_cfg.get('azimuth', 180)
        self.camera.elevation = camera_cfg.get('elevation', -20)
        self.camera.distance = camera_cfg.get('distance', 0.5)
        self.camera.lookat[:] = camera_cfg.get('lookat', [0, 0, 0.05])
        self.last_qpos = None
        self._wrist_lock_mu = threading.Lock()
        self._wrist_locked = True
        self.palm_body_id = None
        self.default_palm_quat = None
        self.default_palm_mat = None
        for bname in (f'{hand}_palm_link', 'palm_link', 'base_link'):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid > 0:
                self.palm_body_id = int(bid)
                self.default_palm_quat = self.model.body_quat[bid].copy()
                mat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(mat, self.default_palm_quat)
                self.default_palm_mat = mat.reshape(3, 3)
                break

    def set_wrist_lock(self, locked: bool):
        with self._wrist_lock_mu:
            self._wrist_locked = bool(locked)

    def get_wrist_lock(self) -> bool:
        with self._wrist_lock_mu:
            return self._wrist_locked

    def _update_palm_orientation(self, points):
        if self.palm_body_id is None:
            return
        if self.get_wrist_lock() or points is None:
            self.model.body_quat[self.palm_body_id] = self.default_palm_quat
            return
        pts = np.asarray(points, dtype=np.float64)
        pts = pts - pts[0:1]
        y_up = pts[9]
        ny = np.linalg.norm(y_up)
        if ny < 1e-6:
            return
        y_up = y_up / ny
        lat = pts[5] - pts[17]
        lat = lat - np.dot(lat, y_up) * y_up
        nx = np.linalg.norm(lat)
        if nx < 1e-6:
            return
        lat = lat / nx
        z_norm = np.cross(lat, y_up)
        # Camera frame (+X right, +Y down, +Z away) -> MuJoCo frame at azimuth=180
        # (camera on +X looking toward -X: right=+Y, up=+Z, away=-X).
        M = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        R_human = np.column_stack([lat, y_up, z_norm])
        # Neutral palm facing camera: index(5) is to the right (+X) of pinky(17) for right hand.
        lat0 = np.array([1.0, 0.0, 0.0]) if self.hand == 'right' else np.array([-1.0, 0.0, 0.0])
        up0 = np.array([0.0, -1.0, 0.0])
        R_neutral = np.column_stack([lat0, up0, np.cross(lat0, up0)])
        R_delta = M @ (R_human @ R_neutral.T) @ M.T
        R_new = R_delta @ self.default_palm_mat
        quat = np.zeros(4, dtype=np.float64)
        self.mj.mju_mat2Quat(quat, R_new.reshape(-1))
        if np.isfinite(quat).all():
            self.model.body_quat[self.palm_body_id] = quat

    def reload_retargeter(self):
        from retarget import Retargeter
        self.retargeter = Retargeter.from_yaml(str(self.config_path), self.hand)

    def process(self, frame, calibration=None):
        start = time.perf_counter()
        if calibration is not None and calibration.consume_reload_request():
            self.reload_retargeter()
        hand = next((h for h in frame['hands'] if h['side'] == self.hand), None)
        if hand is not None:
            points = np.asarray(hand['points'])
            if np.allclose(points, 0):
                hand = None
            else:
                if calibration is not None:
                    calibration.observe(points)
                self.last_qpos = self.retargeter.retarget(points)
                self._update_palm_orientation(points)
                self.apply(self.model, self.data, self.last_qpos, self.cfg,
                           self.retargeter.optimizer.robot.dof_joint_names)
        else:
            if self.get_wrist_lock():
                self._update_palm_orientation(None)
                self.mj.mj_forward(self.model, self.data)
            if calibration is not None:
                calibration.observe(None)
        self.renderer.update_scene(self.data, camera=self.camera)
        image = self.renderer.render()
        ok, jpeg = self.cv2.imencode('.jpg', self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR),
                                     [self.cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError('MuJoCo image encoding failed')
        result = dict(frame)
        result.update(status='live' if hand else 'no_hand', selected_hand=self.hand,
                      simulation=base64.b64encode(jpeg).decode(),
                      processing_ms=round((time.perf_counter() - start) * 1000, 1),
                      qpos=None if self.last_qpos is None else self.last_qpos.tolist())
        return result

    def close(self):
        self.renderer.close()


def resolved_dex5s_gains(args):
    """Explicit gains are final values; absent values retain legacy scaling."""
    from hardware.drivers_dex5s import (
        DEX5S_DEFAULT_LARGE_MOTOR_KP, DEX5S_DEFAULT_LARGE_MOTOR_KD,
        DEX5S_DEFAULT_SMALL_MOTOR_KP, DEX5S_DEFAULT_SMALL_MOTOR_KD,
    )
    defaults = dict(large_motor_kp=DEX5S_DEFAULT_LARGE_MOTOR_KP,
                    large_motor_kd=DEX5S_DEFAULT_LARGE_MOTOR_KD,
                    small_motor_kp=DEX5S_DEFAULT_SMALL_MOTOR_KP,
                    small_motor_kd=DEX5S_DEFAULT_SMALL_MOTOR_KD)
    gains = {}
    for name, default in defaults.items():
        value = getattr(args, 'dex5s_'+name, None)
        value = default*args.dex5s_gain_scale if value is None else value
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and non-negative')
        gains[name] = value
    return gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8090)
    parser.add_argument('--hand', choices=['left', 'right'], default='right')
    parser.add_argument('--config', type=Path, default=ROOT.parent / 'config/retarget.yaml')
    parser.add_argument('--width', type=int, default=720)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--renderer', choices=['three', 'viser', 'mujoco'], default='three', help='3D robot renderer (default: three)')
    parser.add_argument('--viser-port', type=int, default=0, help='Viser WebSocket/HTTP port (0 = auto)')
    parser.add_argument('--gl', choices=['egl', 'glfw', 'osmesa'], default='glfw' if os.environ.get('DISPLAY') else 'egl')
    parser.add_argument('--no-hardware', action='store_true', help='Disable hardware connection buttons')
    parser.add_argument('--camera-config', type=Path)
    parser.add_argument('--camera-status', type=Path)
    parser.add_argument('--input-mode', choices=['video', 'live'], default='live')
    parser.add_argument('--dex5s-dds-interface', default=None)
    parser.add_argument('--dex5s-dds-domain', type=int, default=0)
    parser.add_argument('--dex5s-command-hz', type=float, default=50.)
    parser.add_argument('--dex5s-gain-scale', type=float, default=1.)
    for name in ('large-motor-kp','large-motor-kd','small-motor-kp','small-motor-kd'):
        parser.add_argument('--dex5s-'+name, type=float, default=None,
                            help='Final gain value; overrides gain-scale for this gain')
    parser.add_argument('--dex5s-startup-ramp', type=float, default=2.)
    args = parser.parse_args()
    if (not np.isfinite(args.dex5s_command_hz) or args.dex5s_command_hz <= 0 or
        not np.isfinite(args.dex5s_gain_scale) or args.dex5s_gain_scale <= 0 or
        not np.isfinite(args.dex5s_startup_ramp) or args.dex5s_startup_ramp < 0):
        parser.error('Command rate and gain scale must be positive; ramp must be non-negative')
    try:
        gains = resolved_dex5s_gains(args)
    except ValueError as exc:
        parser.error(str(exc))
    os.environ.setdefault('MUJOCO_GL', args.gl)
    store = FrameStore()
    if args.renderer == 'three':
        from showcase.renderers.three_simulation import ThreeSimulation
        simulation = ThreeSimulation(args.config, args.hand)
    elif args.renderer == 'viser':
        from showcase.renderers.viser_simulation import ViserSimulation
        desired_port = args.viser_port if args.viser_port > 0 else args.port + 1
        try:
            simulation = ViserSimulation(args.config, args.hand, host=args.host, port=desired_port)
        except OSError:
            simulation = ViserSimulation(args.config, args.hand, host=args.host, port=0)
    else:
        simulation = Simulation(args.config, args.hand, args.width, args.height)
    from hardware.showcase_control import ShowcaseHardware

    robot_type = simulation.retargeter.config['robot']['type']

    def hardware_factory():
        from hardware.drivers_dex5s import UnitreeDex5SOutput, dex5s_model_options
        extra = dex5s_model_options(args.hand) if robot_type == 'unitree_dex5s' else {}
        return UnitreeDex5SOutput(
            hand_side=args.hand, dds_domain=args.dex5s_dds_domain,
            dds_interface=args.dex5s_dds_interface, command_hz=args.dex5s_command_hz,
            **gains, **extra,
            startup_ramp_s=args.dex5s_startup_ramp, clamp_to_limits=True, zero_on_close=True,
        )

    supported = robot_type == 'unitree_dex5s'
    enabled = supported and not args.no_hardware
    reason = '本次启动已禁用实物' if args.no_hardware else '当前机器人不支持此实物接口'
    hardware = ShowcaseHardware(hardware_factory, enabled=enabled, disabled_reason=reason)
    from showcase.camera_control import CameraControl
    cameras = CameraControl(args.camera_config, args.input_mode, args.camera_status)
    from showcase.calibration_session import CalibrationSession
    calibration = CalibrationSession(args.config, args.hand, simulation.retargeter)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store, hardware, cameras, calibration, simulation))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'Dex5-S showcase: http://{args.host}:{args.port}', flush=True)
    perf_last = time.monotonic()
    perf_count = 0
    perf_ms = 0.0
    try:
        while True:
            try:
                frame = store.pending.get(timeout=.25)
            except queue.Empty:
                if calibration.consume_reload_request():
                    simulation.reload_retargeter()
                continue
            try:
                if not cameras.is_current_frame(frame):
                    continue
                result = simulation.process(frame, calibration=calibration)
                if not cameras.accept_frame(frame):
                    continue
                hardware.update_target(
                    result['qpos'] if result['status'] == 'live' else None,
                    simulation.retargeter.optimizer.robot.dof_joint_names, frame['received_at'],
                )
                store.publish(result)
                perf_count += 1
                perf_ms += float(result.get('processing_ms') or 0.0)
                now_mono = time.monotonic()
                if now_mono - perf_last >= 5.0 and perf_count > 0:
                    fps = perf_count / (now_mono - perf_last)
                    print(
                        f"[perf] showcase fps={fps:.1f} | process={perf_ms/perf_count:.1f}ms | status={result.get('status')}",
                        flush=True,
                    )
                    perf_last = now_mono
                    perf_count = 0
                    perf_ms = 0.0
            except Exception as exc:
                hardware.update_target(None, [], frame['received_at'], input_valid=False)
                store.publish({**frame, 'status': 'error', 'error': str(exc)})
                print(f'Frame {frame["frame_id"]}: {exc}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        hardware.close()
        server.shutdown()
        server.server_close()
        simulation.close()


if __name__ == '__main__':
    main()
