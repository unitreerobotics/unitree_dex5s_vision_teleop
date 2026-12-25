"""Output driver for the Unitree Dex5S dexterous hand over DDS.

The real Dex5S is **fully actuated**: every one of the 22 URDF joints has its own
motor, so the retargeted qpos maps one-to-one onto the DDS command array. The
DDS interface uses the Unitree Dex5 controller namespace — a ``unitree_hg``
``HandCmd_`` is published on ``rt/dex5/<side>/cmd`` and ``HandState_`` is read
back from ``rt/dex5/<side>/state``.

Mapping is done **by joint name** rather than by a hard-coded index list. The
retargeter hands us ``joint_names`` in Pinocchio DOF order; we look each motor's
joint up by name, so the driver is robust to the optimizer's internal ordering.
The firmware's motor index -> joint order is captured in
``DEX5S_DEFAULT_MOTOR_JOINT_ORDER``. It follows the controller's raw motor order:
index, middle, ring, little, thumb. Override it via ``motor_joint_names`` only
for a controller/firmware version that explicitly documents another order.
"""

import threading
import time

import numpy as np

from .base import HandOutput

DEX5S_NUM_MOTORS = 22

# DDS topics. Kept as module constants so they are trivial to correct if the
# real firmware advertises a different topic string.
DEX5S_TOPICS = {
    "right": {
        "cmd": "rt/dex5/right/cmd",
        "state": "rt/dex5/right/state",
    },
    "left": {
        "cmd": "rt/dex5/left/cmd",
        "state": "rt/dex5/left/state",
    },
}

# Firmware motor index -> joint order, WITHOUT the ``right_``/``left_`` side
# prefix. This is the raw DDS order documented by dex5_dds_open_close.cpp and
# device_mapping.json: index -> middle -> ring -> little -> thumb. It is
# intentionally different from the thumb-first MJCF actuator order. The side
# prefix is added per-hand at runtime.
DEX5S_DEFAULT_MOTOR_JOINT_ORDER = [
    "index_finger_roll1_joint",
    "index_finger_yaw_joint",
    "index_finger_roll2_joint",
    "index_finger_roll3_joint",
    "middle_finger_roll1_joint",
    "middle_finger_yaw_joint",
    "middle_finger_roll2_joint",
    "middle_finger_roll3_joint",
    "ring_finger_roll1_joint",
    "ring_finger_yaw_joint",
    "ring_finger_roll2_joint",
    "ring_finger_roll3_joint",
    "little_finger_pitch_joint",
    "little_finger_roll1_joint",
    "little_finger_yaw_joint",
    "little_finger_roll2_joint",
    "little_finger_roll3_joint",
    "thumb_pitch_joint",
    "thumb_roll_joint",
    "thumb_yaw1_joint",
    "thumb_yaw2_joint",
    "thumb_yaw3_joint",
]

# The controller uses two actuator/reduction groups. Proximal/spread joints
# below use the 332.30736 reduction group (the larger actuator group); all
# remaining joints use the 392.7528 group (the smaller actuator group). Default
# gains match dex5_dds_open_close.cpp exactly.
DEX5S_LARGE_MOTOR_INDICES = (0, 4, 8, 12, 13, 17, 18, 19)
DEX5S_SMALL_MOTOR_INDICES = tuple(
    i for i in range(DEX5S_NUM_MOTORS) if i not in DEX5S_LARGE_MOTOR_INDICES
)
DEX5S_DEFAULT_LARGE_MOTOR_KP = 1.8405
DEX5S_DEFAULT_LARGE_MOTOR_KD = 0.0736
DEX5S_DEFAULT_SMALL_MOTOR_KP = 2.5709
DEX5S_DEFAULT_SMALL_MOTOR_KD = 0.1028
DEX5S_DEFAULT_TEMPERATURE_WARNING_THRESHOLD = 65.0
DEX5S_DEFAULT_TEMPERATURE_WARNING_INTERVAL = 5.0

# Per-joint command limits, keyed by the side-stripped joint name. Taken from
# the MJCF actuator ``ctrlrange`` so hardware commands are clamped to the same
# envelope the simulation validates against.
DEX5S_JOINT_LIMITS = {
    "thumb_pitch_joint": (0.0, 1.57),
    "thumb_roll_joint": (-1.57, 0.13),
    "thumb_yaw1_joint": (0.0, 2.61),
    "thumb_yaw2_joint": (-1.62, 0.07),
    "thumb_yaw3_joint": (-1.62, 0.07),
    "index_finger_roll1_joint": (-0.05, 1.71),
    "index_finger_yaw_joint": (-0.35, 0.35),
    "index_finger_roll2_joint": (-1.62, 0.07),
    "index_finger_roll3_joint": (-1.62, 0.07),
    "middle_finger_roll1_joint": (-0.05, 1.71),
    "middle_finger_yaw_joint": (-0.35, 0.35),
    "middle_finger_roll2_joint": (-1.62, 0.07),
    "middle_finger_roll3_joint": (-1.62, 0.07),
    "ring_finger_roll1_joint": (-0.05, 1.71),
    "ring_finger_yaw_joint": (-0.35, 0.35),
    "ring_finger_roll2_joint": (-1.62, 0.07),
    "ring_finger_roll3_joint": (-1.62, 0.07),
    "little_finger_pitch_joint": (0.0, 0.43),
    "little_finger_roll1_joint": (-0.05, 1.71),
    "little_finger_yaw_joint": (-0.35, 0.35),
    "little_finger_roll2_joint": (-1.62, 0.07),
    "little_finger_roll3_joint": (-1.62, 0.07),
}

# Model joint names in dex5_lonicera DDS order (both hands).
# Motor index order (0..21) matches device_mapping.json:
# index (0..3) -> middle (4..7) -> ring (8..11) -> little (12..16) -> thumb (17..21).
DEX5S_MODEL_MOTOR_JOINT_ORDER = [
    "index-finger_roll1_joint",
    "index-finger_yaw_joint",
    "index-finger_roll2_joint",
    "index-finger_roll3_joint",
    "middle-finger_roll1_joint",
    "middle-finger_yaw_joint",
    "middle-finger_roll2_joint",
    "middle-finger_roll3_joint",
    "ring-finger_roll1_joint",
    "ring-finger_yaw_joint",
    "ring-finger_roll2_joint",
    "ring-finger_roll3_joint",
    "little-finger_pitch_joint",
    "little-finger_roll1_joint",
    "little-finger_yaw_joint",
    "little-finger_roll2_joint",
    "little-finger_roll3_joint",
    "thumb_pitch_joint",
    "thumb_roll_joint",
    "thumb_yaw1_joint",
    "thumb_yaw2_joint",
    "thumb_yaw3_joint",
]

DEX5S_MODEL_JOINT_LIMITS = {
    "thumb_pitch_joint": (-1.57, 0.0),
    "thumb_roll_joint": (-1.57, 0.13),
    "thumb_yaw1_joint": (-0.175, 1.57),
    "thumb_yaw2_joint": (-1.62, 0.07),
    "thumb_yaw3_joint": (-1.62, 0.07),
    "index-finger_roll1_joint": (-0.05, 1.71),
    "index-finger_yaw_joint": (-0.35, 0.35),
    "index-finger_roll2_joint": (-1.62, 0.07),
    "index-finger_roll3_joint": (-1.62, 0.07),
    "middle-finger_roll1_joint": (-0.05, 1.71),
    "middle-finger_yaw_joint": (-0.35, 0.35),
    "middle-finger_roll2_joint": (-1.62, 0.07),
    "middle-finger_roll3_joint": (-1.62, 0.07),
    "ring-finger_roll1_joint": (-0.05, 1.71),
    "ring-finger_yaw_joint": (-0.35, 0.35),
    "ring-finger_roll2_joint": (-1.62, 0.07),
    "ring-finger_roll3_joint": (-1.62, 0.07),
    "little-finger_pitch_joint": (-0.43, 0.0),
    "little-finger_roll1_joint": (-1.71, 0.05),
    "little-finger_yaw_joint": (-0.35, 0.35),
    "little-finger_roll2_joint": (-1.62, 0.07),
    "little-finger_roll3_joint": (-1.62, 0.07),
}

DEX5S_MODEL_JOINT_LIMITS_LEFT = {
    "thumb_pitch_joint": (-1.57, 0.0),
    "thumb_roll_joint": (-1.57, 0.13),
    "thumb_yaw1_joint": (-1.57, 0.17),
    "thumb_yaw2_joint": (-0.07, 1.62),
    "thumb_yaw3_joint": (-0.07, 1.62),
    "index-finger_roll1_joint": (-1.71, 0.05),
    "index-finger_yaw_joint": (-0.35, 0.35),
    "index-finger_roll2_joint": (-1.62, 0.07),
    "index-finger_roll3_joint": (-1.62, 0.07),
    "middle-finger_roll1_joint": (-1.71, 0.05),
    "middle-finger_yaw_joint": (-0.35, 0.35),
    "middle-finger_roll2_joint": (-1.62, 0.07),
    "middle-finger_roll3_joint": (-1.62, 0.07),
    "ring-finger_roll1_joint": (-1.71, 0.05),
    "ring-finger_yaw_joint": (-0.35, 0.35),
    "ring-finger_roll2_joint": (-1.62, 0.07),
    "ring-finger_roll3_joint": (-1.62, 0.07),
    "little-finger_pitch_joint": (0.0, 0.43),
    "little-finger_roll1_joint": (-1.71, 0.05),
    "little-finger_yaw_joint": (-0.35, 0.35),
    "little-finger_roll2_joint": (-1.62, 0.07),
    "little-finger_roll3_joint": (-1.62, 0.07),
}

# The left URDF uses -Z for thumb yaw1 while the DDS bridge uses the opposite
# sign for motor 19. This conversion is independent of the encoder direction
# bits handled internally by the bridge.
def dex5s_model_options(side):
    return dict(
        motor_joint_names=DEX5S_MODEL_MOTOR_JOINT_ORDER,
        joint_limits=DEX5S_MODEL_JOINT_LIMITS_LEFT if side == "left" else DEX5S_MODEL_JOINT_LIMITS,
        dds_reversed_joints=("left_thumb_yaw1_joint",) if side == "left" else (),
    )


_MOTOR_MODE_ENABLED = 1  # position control


def _strip_side(joint_name: str) -> str:
    """Drop a leading ``right_``/``left_`` prefix for side-agnostic lookups."""
    for prefix in ("right_", "left_"):
        if joint_name.startswith(prefix):
            return joint_name[len(prefix) :]
    return joint_name


class UnitreeDex5SOutput(HandOutput):
    """Publish retargeted Dex5S qpos to the real hand over DDS."""

    def __init__(
        self,
        hand_side: str = "right",
        large_motor_kp: float = DEX5S_DEFAULT_LARGE_MOTOR_KP,
        large_motor_kd: float = DEX5S_DEFAULT_LARGE_MOTOR_KD,
        small_motor_kp: float = DEX5S_DEFAULT_SMALL_MOTOR_KP,
        small_motor_kd: float = DEX5S_DEFAULT_SMALL_MOTOR_KD,
        command_hz: float = 50.0,
        dds_domain: int = 0,
        dds_interface: str | None = None,
        motor_joint_names: list[str] | None = None,
        joint_limits: dict[str, tuple[float, float]] | None = None,
        clamp_to_limits: bool = True,
        zero_on_close: bool = True,
        state_timeout: float = 5.0,
        state_max_age: float = 0.5,
        startup_ramp_s: float = 2.0,
        temperature_warning_threshold: float = DEX5S_DEFAULT_TEMPERATURE_WARNING_THRESHOLD,
        temperature_warning_interval: float = DEX5S_DEFAULT_TEMPERATURE_WARNING_INTERVAL,
        dds_reversed_joints: tuple[str, ...] = (),
    ):
        if hand_side not in DEX5S_TOPICS:
            raise ValueError(f"Dex5S hand_side must be 'left' or 'right', got {hand_side!r}")
        gains = {
            "large_motor_kp": large_motor_kp,
            "large_motor_kd": large_motor_kd,
            "small_motor_kp": small_motor_kp,
            "small_motor_kd": small_motor_kd,
        }
        for name, value in gains.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"Dex5S {name} must be non-negative, got {value}")
        if command_hz <= 0:
            raise ValueError(f"Dex5S command rate must be positive, got {command_hz}")
        if state_timeout <= 0:
            raise ValueError(f"Dex5S state timeout must be positive, got {state_timeout}")
        if state_max_age <= 0:
            raise ValueError(f"Dex5S state max age must be positive, got {state_max_age}")
        if startup_ramp_s < 0:
            raise ValueError(f"Dex5S startup ramp must be non-negative, got {startup_ramp_s}")
        if not np.isfinite(temperature_warning_threshold):
            raise ValueError(
                "Dex5S temperature warning threshold must be finite, got "
                f"{temperature_warning_threshold}"
            )
        if not np.isfinite(temperature_warning_interval) or temperature_warning_interval < 0:
            raise ValueError(
                "Dex5S temperature warning interval must be non-negative and finite, got "
                f"{temperature_warning_interval}"
            )

        self._hand_side = hand_side
        self._kp = np.full(DEX5S_NUM_MOTORS, float(small_motor_kp), dtype=np.float64)
        self._kd = np.full(DEX5S_NUM_MOTORS, float(small_motor_kd), dtype=np.float64)
        self._kp[list(DEX5S_LARGE_MOTOR_INDICES)] = float(large_motor_kp)
        self._kd[list(DEX5S_LARGE_MOTOR_INDICES)] = float(large_motor_kd)
        self._min_command_period = 1.0 / float(command_hz)
        self._dds_interface = dds_interface or None
        self._last_command_time = -float("inf")
        self._clamp_to_limits = bool(clamp_to_limits)
        self._zero_on_close = bool(zero_on_close)
        self._state_max_age = float(state_max_age)
        self._startup_ramp_s = float(startup_ramp_s)
        self._startup_ramp_start = None
        self._startup_position = None
        self._temperature_warning_threshold = float(temperature_warning_threshold)
        self._temperature_warning_interval = float(temperature_warning_interval)
        self._last_temperature_warning_time = -float("inf")
        self._hot_motor_indices: tuple[int, ...] = ()
        self._connected = False
        self._released = False

        # DDS motor index -> joint name (with side prefix restored).
        side_prefix = f"{hand_side}_"
        stripped_order = motor_joint_names or DEX5S_DEFAULT_MOTOR_JOINT_ORDER
        if len(stripped_order) != DEX5S_NUM_MOTORS:
            raise ValueError(
                f"Dex5S motor_joint_names must list {DEX5S_NUM_MOTORS} joints, "
                f"got {len(stripped_order)}"
            )
        self._motor_joint_names = [
            name if name.startswith(("right_", "left_")) else side_prefix + name
            for name in stripped_order
        ]
        # Keep feedback, hold, limits and the startup ramp in model coordinates.
        self._dds_sign = np.ones(DEX5S_NUM_MOTORS)
        for name in dds_reversed_joints:
            self._dds_sign[self._motor_joint_names.index(name)] = -1.0
        # Precompute clamp bounds in model coordinates.
        self._motor_lo = np.full(DEX5S_NUM_MOTORS, -np.inf, dtype=np.float64)
        self._motor_hi = np.full(DEX5S_NUM_MOTORS, np.inf, dtype=np.float64)
        limits_table = DEX5S_JOINT_LIMITS if joint_limits is None else joint_limits
        if self._clamp_to_limits:
            for i, name in enumerate(self._motor_joint_names):
                limits = limits_table.get(_strip_side(name))
                if limits is not None:
                    self._motor_lo[i], self._motor_hi[i] = limits

        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelPublisher,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (
                HandCmd_,
                HandState_,
                MotorCmd_,
            )
        except ImportError as exc:
            raise ImportError(
                "unitree_sdk2py is required for Unitree Dex5S control. Install the "
                "Unitree SDK2 python package and verify with "
                '`python -c "import unitree_sdk2py"`.'
            ) from exc

        # Do not hide DDS setup failures. The SDK treats repeated initialization
        # in one process as a successful no-op, so an exception here is a real
        # configuration error (for example an invalid network interface).
        ChannelFactoryInitialize(dds_domain, self._dds_interface)

        topics = DEX5S_TOPICS[hand_side]
        self._pub_cmd = None
        self._sub_state = None
        self._state_lock = threading.Lock()
        self._state_position = np.zeros(DEX5S_NUM_MOTORS, dtype=np.float64)
        # MotorState_.temperature contains two temperature readings per motor.
        self._state_temperature = np.full((DEX5S_NUM_MOTORS, 2), np.nan, dtype=np.float64)
        self._state_stamp = 0.0
        self._state_ready = threading.Event()

        try:
            self._pub_cmd = ChannelPublisher(topics["cmd"], HandCmd_)
            self._sub_state = ChannelSubscriber(topics["state"], HandState_)
            self._pub_cmd.Init()
            self._sub_state.Init(self._on_state)

            # Pre-allocate the command message; no enabled command is published
            # until a complete, fresh HandState_ has been received.
            self._cmd_msg = HandCmd_(
                [
                    MotorCmd_(_MOTOR_MODE_ENABLED, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
                    for _ in range(DEX5S_NUM_MOTORS)
                ],
                [0, 0, 0, 0],
            )

            print(
                f"Waiting for Dex5S state on {topics['state']} "
                f"(timeout={state_timeout:g}s)..."
            )
            if not self._state_ready.wait(timeout=state_timeout):
                raise RuntimeError(
                    f"No complete Dex5S HandState_ received on {topics['state']} within "
                    f"{state_timeout:g}s. Start dex5_anemone and verify the hand side, "
                    f"DDS domain ({dds_domain}) and network interface "
                    f"({self._dds_interface or 'auto'})."
                )
        except BaseException:
            self._close_channels()
            raise

        self._connected = True
        print(
            f"Connected to Unitree Dex5S ({hand_side}) over DDS "
            f"[cmd={topics['cmd']}, state={topics['state']}, "
            f"interface={self._dds_interface or 'auto'}, command_hz={command_hz:g}, "
            f"clamp={self._clamp_to_limits}]."
        )
        print(
            "  Dex5S gains: "
            f"large(kp={large_motor_kp:g}, kd={large_motor_kd:g}), "
            f"small(kp={small_motor_kp:g}, kd={small_motor_kd:g})."
        )
        print(
            "  Dex5S motor temperature warning: "
            f"> {self._temperature_warning_threshold:g} degC "
            f"(repeat every {self._temperature_warning_interval:g}s while hot)."
        )
        print(
            "  Dex5S motor order (verify against hardware): "
            + ", ".join(self._motor_joint_names)
        )

    def _on_state(self, msg):
        """DDS callback: update positions and monitor both motor temperatures."""
        if msg is None or len(msg.motor_state) < DEX5S_NUM_MOTORS:
            return
        now = time.monotonic()
        try:
            temperature = np.asarray(
                [msg.motor_state[i].temperature for i in range(DEX5S_NUM_MOTORS)],
                dtype=np.float64,
            )
        except (AttributeError, TypeError, ValueError):
            temperature = None

        position = np.asarray(
            [msg.motor_state[i].q for i in range(DEX5S_NUM_MOTORS)],
            dtype=np.float64,
        )
        position_is_valid = np.all(np.isfinite(position))
        warning = None
        with self._state_lock:
            if temperature is not None and temperature.shape == self._state_temperature.shape:
                self._state_temperature[:] = temperature
                hot_motor_indices = tuple(
                    np.flatnonzero(
                        np.any(
                            np.isfinite(temperature)
                            & (temperature > self._temperature_warning_threshold),
                            axis=1,
                        )
                    ).tolist()
                )
                hot_set_changed = hot_motor_indices != self._hot_motor_indices
                if hot_motor_indices and (
                    hot_set_changed
                    or now - self._last_temperature_warning_time
                    >= self._temperature_warning_interval
                ):
                    warning = self._format_temperature_warning(
                        temperature, hot_motor_indices
                    )
                    self._last_temperature_warning_time = now
                self._hot_motor_indices = hot_motor_indices

            if position_is_valid:
                self._state_position[:] = position * self._dds_sign
                self._state_stamp = now

        if warning is not None:
            print(warning, flush=True)
        if position_is_valid:
            self._state_ready.set()

    def _format_temperature_warning(
        self, temperature: np.ndarray, hot_motor_indices: tuple[int, ...]
    ) -> str:
        details = "; ".join(
            f"motor {i} ({self._motor_joint_names[i]})="
            f"[{temperature[i, 0]:g}, {temperature[i, 1]:g}] degC"
            for i in hot_motor_indices
        )
        return (
            "WARNING: Dex5S motor temperature exceeds "
            f"{self._temperature_warning_threshold:g} degC: {details}"
        )

    def _fresh_state_position(self, now: float) -> np.ndarray:
        """Return the latest complete motor state or fail closed if it is stale."""
        with self._state_lock:
            position = self._state_position.copy()
            stamp = self._state_stamp
        age = now - stamp
        if stamp <= 0.0 or age > self._state_max_age:
            raise RuntimeError(
                f"Dex5S HandState_ is stale ({age:.3f}s; maximum "
                f"{self._state_max_age:g}s). Commands were stopped; check "
                "dex5_anemone and the DDS connection."
            )
        return position

    def _qpos_to_motor_cmd(self, qpos: np.ndarray, joint_names: list[str], *, clamp=True) -> np.ndarray:
        output = np.asarray(qpos, dtype=np.float64)
        if output.ndim != 1:
            raise ValueError(f"Expected 1-D Dex5S retarget output, got shape {output.shape}")
        if output.shape[0] != len(joint_names):
            raise ValueError(
                "Dex5S qpos/joint-name length mismatch: "
                f"{output.shape[0]} positions vs {len(joint_names)} names"
            )
        if not np.all(np.isfinite(output)):
            raise ValueError("Invalid Dex5S retarget output: contains NaN/Inf")

        name_to_position = dict(zip(joint_names, output))
        if len(name_to_position) != len(joint_names):
            raise ValueError("Dex5S retarget joint names contain duplicates")

        cmd = np.empty(DEX5S_NUM_MOTORS, dtype=np.float64)
        missing: list[str] = []
        for i, name in enumerate(self._motor_joint_names):
            if name not in name_to_position:
                missing.append(name)
                continue
            cmd[i] = name_to_position[name]
        if missing:
            raise ValueError(
                "Dex5S retarget output is missing motor joint(s): " + ", ".join(missing)
            )

        if self._clamp_to_limits and clamp:
            cmd = np.clip(cmd, self._motor_lo, self._motor_hi)
        return cmd

    def send(self, qpos, joint_names):
        self._send(qpos, joint_names)

    def send_hold(self, qpos, joint_names):
        """Hold a measured snapshot exactly, without retarget limits or blending."""
        self._send(qpos, joint_names, hold=True)

    def _send(self, qpos, joint_names, *, hold=False):
        now = time.monotonic()
        if now - self._last_command_time < self._min_command_period:
            return

        state_position = self._fresh_state_position(now)
        cmd = self._qpos_to_motor_cmd(qpos, joint_names, clamp=not hold)

        # Blend control authority in from the measured pose. The target remains
        # live during the ramp, so callers that already ramp their target do not
        # suffer a jump when this startup ramp finishes.
        if not hold and self._startup_ramp_start is None:
            self._startup_ramp_start = now
            self._startup_position = state_position
        if not hold and self._startup_ramp_s > 0.0:
            alpha = min(1.0, (now - self._startup_ramp_start) / self._startup_ramp_s)
            if alpha < 1.0:
                cmd = (1.0 - alpha) * self._startup_position + alpha * cmd

        for i in range(DEX5S_NUM_MOTORS):
            motor_cmd = self._cmd_msg.motor_cmd[i]
            motor_cmd.mode = _MOTOR_MODE_ENABLED
            motor_cmd.q = float(cmd[i] * self._dds_sign[i])
            motor_cmd.dq = 0.0
            motor_cmd.tau = 0.0
            motor_cmd.kp = float(self._kp[i])
            motor_cmd.kd = float(self._kd[i])

        self._pub_cmd.Write(self._cmd_msg)
        self._last_command_time = now
        self._released = False

    def get_state_age(self) -> float:
        """Age of the latest valid DDS motor feedback, in seconds."""
        with self._state_lock:
            stamp = self._state_stamp
        return time.monotonic() - stamp if stamp > 0.0 else float("inf")

    def reset_startup_ramp(self):
        """Restart the measured-pose ramp when a caller explicitly resumes control."""
        self._startup_ramp_start = None
        self._startup_position = None

    def get_joint_positions(self) -> np.ndarray:
        """Latest measured model angles in DDS motor order (may be stale)."""
        with self._state_lock:
            return self._state_position.copy()

    def get_hold_target(self):
        """Snapshot fresh measured positions with the matching DDS joint order."""
        positions = self._fresh_state_position(time.monotonic())
        if not np.isfinite(positions).all():
            raise ValueError('无法读取有效的实测关节位置')
        return positions, list(self._motor_joint_names)

    def get_motor_temperatures(self) -> np.ndarray:
        """Latest two DDS temperature readings per motor, shape ``(22, 2)``."""
        with self._state_lock:
            return self._state_temperature.copy()

    def _close_channels(self):
        """Close any DDS channels created so far."""
        for channel in (self._sub_state, self._pub_cmd):
            if channel is None:
                continue
            try:
                channel.Close()
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                print(f"Warning: failed to close a Dex5S DDS channel: {exc}")

    def release(self):
        """Set every motor's position and damping gains to zero immediately."""
        if not getattr(self, "_connected", False) or self._released:
            return

        for i in range(DEX5S_NUM_MOTORS):
            motor_cmd = self._cmd_msg.motor_cmd[i]
            motor_cmd.mode = _MOTOR_MODE_ENABLED
            motor_cmd.q = 0.0
            motor_cmd.dq = 0.0
            motor_cmd.tau = 0.0
            motor_cmd.kp = 0.0
            motor_cmd.kd = 0.0
        self._pub_cmd.Write(self._cmd_msg)
        self._released = True
        time.sleep(0.1)

    def close(self):
        if not getattr(self, "_connected", False):
            return

        try:
            if self._zero_on_close:
                # Release: zero the position gains so the hand goes limp rather
                # than holding its last commanded pose after we stop streaming.
                self.release()
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Dex5S release-on-close failed: {exc}")

        self._close_channels()
        self._connected = False
        print(f"Closed Unitree Dex5S ({self._hand_side}) DDS connection.")


__all__ = [
    "UnitreeDex5SOutput",
    "DEX5S_DEFAULT_LARGE_MOTOR_KP",
    "DEX5S_DEFAULT_LARGE_MOTOR_KD",
    "DEX5S_DEFAULT_SMALL_MOTOR_KP",
    "DEX5S_DEFAULT_SMALL_MOTOR_KD",
    "DEX5S_DEFAULT_TEMPERATURE_WARNING_THRESHOLD",
    "DEX5S_DEFAULT_TEMPERATURE_WARNING_INTERVAL",
    "DEX5S_LARGE_MOTOR_INDICES",
    "DEX5S_SMALL_MOTOR_INDICES",
]
