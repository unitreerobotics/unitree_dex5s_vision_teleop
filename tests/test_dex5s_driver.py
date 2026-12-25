"""Hardware-free safety and DDS wiring tests for the Dex5S output driver."""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest



from hardware.drivers_dex5s import (  # noqa: E402
    DEX5S_DEFAULT_LARGE_MOTOR_KD,
    DEX5S_DEFAULT_LARGE_MOTOR_KP,
    DEX5S_DEFAULT_SMALL_MOTOR_KD,
    DEX5S_DEFAULT_SMALL_MOTOR_KP,
    DEX5S_LARGE_MOTOR_INDICES,
    DEX5S_SMALL_MOTOR_INDICES,
    UnitreeDex5SOutput,
)


@pytest.fixture
def fake_sdk(monkeypatch):
    factory_calls = []

    class MotorCmd:
        def __init__(self, mode, q, dq, tau, kp, kd, reserve):
            self.mode = mode
            self.q = q
            self.dq = dq
            self.tau = tau
            self.kp = kp
            self.kd = kd
            self.reserve = reserve

    class HandCmd:
        def __init__(self, motor_cmd, reserve):
            self.motor_cmd = motor_cmd
            self.reserve = reserve

    class HandState:
        def __init__(self, positions, temperatures=None):
            if temperatures is None:
                temperatures = [[30, 31] for _ in positions]
            self.motor_state = [
                types.SimpleNamespace(q=q, temperature=temperature)
                for q, temperature in zip(positions, temperatures)
            ]

    class Publisher:
        instances = []

        def __init__(self, topic, _message_type):
            self.topic = topic
            self.writes = []
            self.gain_writes = []
            self.closed = False
            self.__class__.instances.append(self)

        def Init(self):
            pass

        def Write(self, message):
            self.writes.append(np.array([motor.q for motor in message.motor_cmd]))
            self.gain_writes.append(
                (
                    np.array([motor.kp for motor in message.motor_cmd]),
                    np.array([motor.kd for motor in message.motor_cmd]),
                )
            )
            return True

        def Close(self):
            self.closed = True

    class Subscriber:
        emit_state = True
        instances = []

        def __init__(self, topic, _message_type):
            self.topic = topic
            self.closed = False
            self.__class__.instances.append(self)

        def Init(self, handler=None, queueLen=0):
            del queueLen
            self.handler = handler
            if self.emit_state:
                handler(HandState([0.02] * 22))

        def Close(self):
            self.closed = True

    def initialize(domain, interface):
        factory_calls.append((domain, interface))

    channel_module = types.ModuleType("unitree_sdk2py.core.channel")
    channel_module.ChannelFactoryInitialize = initialize
    channel_module.ChannelPublisher = Publisher
    channel_module.ChannelSubscriber = Subscriber

    dds_module = types.ModuleType("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    dds_module.HandCmd_ = HandCmd
    dds_module.HandState_ = HandState
    dds_module.MotorCmd_ = MotorCmd

    modules = {
        "unitree_sdk2py": types.ModuleType("unitree_sdk2py"),
        "unitree_sdk2py.core": types.ModuleType("unitree_sdk2py.core"),
        "unitree_sdk2py.core.channel": channel_module,
        "unitree_sdk2py.idl": types.ModuleType("unitree_sdk2py.idl"),
        "unitree_sdk2py.idl.unitree_hg": types.ModuleType("unitree_sdk2py.idl.unitree_hg"),
        "unitree_sdk2py.idl.unitree_hg.msg": types.ModuleType(
            "unitree_sdk2py.idl.unitree_hg.msg"
        ),
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": dds_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    return types.SimpleNamespace(
        factory_calls=factory_calls,
        channel_module=channel_module,
        HandState=HandState,
        Publisher=Publisher,
        Subscriber=Subscriber,
    )


def test_dds_interface_default_rate_and_measured_pose_ramp(fake_sdk):
    output = UnitreeDex5SOutput(
        dds_domain=7,
        dds_interface="eth-test",
        startup_ramp_s=0.1,
        state_max_age=1.0,
        zero_on_close=False,
    )
    publisher = fake_sdk.Publisher.instances[-1]
    subscriber = fake_sdk.Subscriber.instances[-1]

    assert fake_sdk.factory_calls[-1] == (7, "eth-test")
    assert output._min_command_period == pytest.approx(1.0 / 50.0)
    assert publisher.topic == "rt/dex5/right/cmd"
    assert subscriber.topic == "rt/dex5/right/state"

    # Bypass rate limiting so the test can sample two points on the ramp.
    output._min_command_period = 0.0
    output.send(np.zeros(22), output._motor_joint_names)
    np.testing.assert_allclose(publisher.writes[-1], 0.02)
    kp, kd = publisher.gain_writes[-1]
    np.testing.assert_allclose(kp[list(DEX5S_LARGE_MOTOR_INDICES)], DEX5S_DEFAULT_LARGE_MOTOR_KP)
    np.testing.assert_allclose(kd[list(DEX5S_LARGE_MOTOR_INDICES)], DEX5S_DEFAULT_LARGE_MOTOR_KD)
    np.testing.assert_allclose(kp[list(DEX5S_SMALL_MOTOR_INDICES)], DEX5S_DEFAULT_SMALL_MOTOR_KP)
    np.testing.assert_allclose(kd[list(DEX5S_SMALL_MOTOR_INDICES)], DEX5S_DEFAULT_SMALL_MOTOR_KD)

    time.sleep(0.03)
    output.send(np.zeros(22), output._motor_joint_names)
    assert np.all((publisher.writes[-1] > 0.0) & (publisher.writes[-1] < 0.02))
    output.close()


def test_missing_bridge_state_fails_closed_and_cleans_up(fake_sdk):
    fake_sdk.Subscriber.emit_state = False

    with pytest.raises(RuntimeError, match="Start dex5_anemone"):
        UnitreeDex5SOutput(state_timeout=0.01, zero_on_close=False)

    assert fake_sdk.Subscriber.instances[-1].closed
    assert fake_sdk.Publisher.instances[-1].closed


def test_large_and_small_motor_gains_can_be_set_independently(fake_sdk):
    output = UnitreeDex5SOutput(
        large_motor_kp=1.1,
        large_motor_kd=1.2,
        small_motor_kp=2.1,
        small_motor_kd=2.2,
        startup_ramp_s=0.0,
        zero_on_close=False,
    )
    output.send(np.zeros(22), output._motor_joint_names)
    kp, kd = fake_sdk.Publisher.instances[-1].gain_writes[-1]

    np.testing.assert_allclose(kp[list(DEX5S_LARGE_MOTOR_INDICES)], 1.1)
    np.testing.assert_allclose(kd[list(DEX5S_LARGE_MOTOR_INDICES)], 1.2)
    np.testing.assert_allclose(kp[list(DEX5S_SMALL_MOTOR_INDICES)], 2.1)
    np.testing.assert_allclose(kd[list(DEX5S_SMALL_MOTOR_INDICES)], 2.2)
    output.close()


def test_release_zeroes_all_gains_even_when_zero_on_close_is_disabled(fake_sdk):
    output = UnitreeDex5SOutput(zero_on_close=False)
    publisher = fake_sdk.Publisher.instances[-1]

    output.release()

    kp, kd = publisher.gain_writes[-1]
    np.testing.assert_array_equal(kp, np.zeros(22))
    np.testing.assert_array_equal(kd, np.zeros(22))
    assert output._connected
    output.close()


def test_dds_initialization_error_is_not_swallowed(fake_sdk):
    def fail_initialize(_domain, _interface):
        raise RuntimeError("DDS init failed")

    fake_sdk.channel_module.ChannelFactoryInitialize = fail_initialize
    with pytest.raises(RuntimeError, match="DDS init failed"):
        UnitreeDex5SOutput()


def test_stale_state_stops_command_publication(fake_sdk):
    output = UnitreeDex5SOutput(state_max_age=0.1, zero_on_close=False)
    publisher = fake_sdk.Publisher.instances[-1]
    with output._state_lock:
        output._state_stamp = time.monotonic() - 1.0

    with pytest.raises(RuntimeError, match="HandState_ is stale"):
        output.send(np.zeros(22), output._motor_joint_names)

    assert publisher.writes == []
    output.close()


def test_motor_temperature_warning_uses_both_dds_readings(fake_sdk, capsys):
    output = UnitreeDex5SOutput(
        temperature_warning_interval=60.0,
        zero_on_close=False,
    )
    subscriber = fake_sdk.Subscriber.instances[-1]
    capsys.readouterr()

    temperatures = [[30, 31] for _ in range(22)]
    temperatures[3] = [65, 66]
    subscriber.handler(fake_sdk.HandState([0.02] * 22, temperatures))

    warning = capsys.readouterr().out
    assert "WARNING: Dex5S motor temperature exceeds 65 degC" in warning
    assert "motor 3 (right_index_finger_roll3_joint)=[65, 66] degC" in warning
    np.testing.assert_allclose(output.get_motor_temperatures(), temperatures)

    # Repeated hot samples are throttled so the DDS callback does not flood the terminal.
    subscriber.handler(fake_sdk.HandState([0.02] * 22, temperatures))
    assert capsys.readouterr().out == ""

    # Returning to the threshold is safe; a later crossing warns immediately again.
    temperatures[3] = [65, 65]
    subscriber.handler(fake_sdk.HandState([0.02] * 22, temperatures))
    assert capsys.readouterr().out == ""
    temperatures[3] = [66, 65]
    subscriber.handler(fake_sdk.HandState([0.02] * 22, temperatures))
    assert "motor 3" in capsys.readouterr().out
    output.close()


def test_hold_target_is_fresh_measured_pose_in_motor_order(fake_sdk):
    output=UnitreeDex5SOutput(zero_on_close=False)
    try:
        positions,names=output.get_hold_target()
        np.testing.assert_allclose(positions,.02)
        assert names==output._motor_joint_names
        positions[:]=99
        np.testing.assert_allclose(output.get_joint_positions(),.02)
        output._state_stamp=time.monotonic()-2
        with pytest.raises(RuntimeError,match='stale'):output.get_hold_target()
    finally:
        output.close()


def test_measured_hold_bypasses_limits_but_tracking_still_clamps(fake_sdk):
    output=UnitreeDex5SOutput(zero_on_close=False,startup_ramp_s=0)
    try:
        output._min_command_period=0
        measured=np.full(22,2.5)
        fake_sdk.Subscriber.instances[-1].handler(fake_sdk.HandState(measured))
        positions,names=output.get_hold_target()
        np.testing.assert_allclose(positions,measured)
        output.send_hold(positions,names)
        np.testing.assert_allclose(fake_sdk.Publisher.instances[-1].writes[-1],measured)
        output.send(positions,names)
        np.testing.assert_allclose(fake_sdk.Publisher.instances[-1].writes[-1],np.clip(measured,output._motor_lo,output._motor_hi))
        output._state_stamp=time.monotonic()-2
        with pytest.raises(RuntimeError,match='stale'):output.send_hold(positions,names)
    finally:
        output.close()


@pytest.mark.parametrize("side", ["left", "right"])
def test_model_dds_yaw_feedback_hold_ramp_and_limits(fake_sdk, side):
    from hardware.drivers_dex5s import dex5s_model_options
    from retarget.kinematics import Dex5Hand

    hand = Dex5Hand(side)
    output = UnitreeDex5SOutput(hand_side=side, startup_ramp_s=1, zero_on_close=False,
                                **dex5s_model_options(side))
    try:
        output._min_command_period = 0
        writes = fake_sdk.Publisher.instances[-1].writes
        yaw_indices = [1, 5, 9, 14]
        measured = np.zeros(22)
        measured[yaw_indices] = [0.11, -0.07, 0.03, -0.13]
        measured[19] = 0.6
        fake_sdk.Subscriber.instances[-1].handler(fake_sdk.HandState(measured))
        hold, names = output.get_hold_target()
        np.testing.assert_allclose(hold[yaw_indices], measured[yaw_indices])
        assert hold[19] == (-0.6 if side == "left" else 0.6)
        output.send_hold(hold, names)
        np.testing.assert_allclose(writes[-1], measured)

        target = hand.neutral.copy()
        expected = np.zeros(22)
        for idx, finger, angle in zip(yaw_indices, ["index", "middle", "ring", "little"],
                                      [-0.2, 0.1, 0.25, -0.15]):
            target[hand.dof_joint_names.index(f"{side}_{finger}-finger_yaw_joint")] = angle
            expected[idx] = angle
        thumb = hand.dof_joint_names.index(f"{side}_thumb_yaw1_joint")
        target[thumb] = -0.8 if side == "left" else 0.8
        expected[19] = 0.8
        output.send(target, hand.dof_joint_names)
        np.testing.assert_allclose(writes[-1], measured)
        output._startup_ramp_start -= 2
        output.send(target, hand.dof_joint_names)
        np.testing.assert_allclose(writes[-1], expected)
        bounds = (1.57, -0.17) if side == "left" else (-0.175, 1.57)
        for angle, bound in zip((-2, 2), bounds):
            target[thumb] = angle
            output.send(target, hand.dof_joint_names)
            assert writes[-1][19] == pytest.approx(bound)
    finally:
        output.close()
