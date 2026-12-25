"""No device commands: hardware control lifecycle is tested with a recording driver."""
import json
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from hardware.showcase_control import ShowcaseHardware
from showcase.server import FrameStore, make_handler


class Driver:
    def __init__(self):
        self.sent = []
        self.releases = 0
        self.closes = 0
        self.ramps = 0
        self.age = .01
        self.fail_send = False
        self.measured = np.array([.42, -.12])

    def get_state_age(self):
        return self.age

    def reset_startup_ramp(self):
        self.ramps += 1

    def get_hold_target(self):
        return self.measured.copy(), ['a', 'b']

    def send(self, qpos, names):
        if self.fail_send:
            raise RuntimeError('write failed')
        self.sent.append((qpos.copy(), names[:]))

    def send_hold(self, qpos, names):
        self.send(qpos, names)

    def release(self):
        self.releases += 1

    def close(self):
        self.closes += 1


def wait_for(predicate):
    deadline = time.monotonic() + 1
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.005)


@pytest.fixture
def setup():
    driver = Driver()
    now = [100.]
    control = ShowcaseHardware(lambda: driver, clock=lambda: now[0], start_worker=False)
    control.connect()
    wait_for(lambda: control.read()['status'] == 'connected')
    yield control, driver, now
    control.close()


def target(control, now):
    control.update_target([.1, .2], ['a', 'b'], now[0])


def test_connect_does_not_send_and_start_requires_tracking(setup):
    control, driver, now = setup
    control.tick()
    assert driver.sent == []
    with pytest.raises(ValueError, match='实时'):
        control.start('page')
    target(control, now)
    control.start('page')
    control.tick()
    np.testing.assert_allclose(driver.sent[0][0], [.1, .2])
    assert driver.sent[0][1] == ['a', 'b']
    control.stop()
    control.tick()
    assert len(driver.sent) == 1 and driver.releases == 1
    control.start('page')
    assert driver.ramps == 2


def test_no_hand_start_holds_measured_pose_then_blends_into_tracking(setup):
    control, driver, now = setup
    target(control, now)
    control.update_target(None, [], now[0])
    assert control.read()['start_ready'] and not control.read()['tracking_ready']
    control.start('page');control.tick()
    assert control.read()['control_mode'] == 'hold'
    np.testing.assert_allclose(driver.sent[-1][0], [.42, -.12])
    driver.measured[:] = [.8, .9]
    for _ in range(5):
        now[0] += .2
        control.update_target(None, [], now[0]);control.heartbeat('page');control.tick()
        np.testing.assert_allclose(driver.sent[-1][0], [.42, -.12])
    assert driver.releases == 0
    target(control, now);control.tick()
    assert control.read()['control_mode'] == 'tracking' and driver.ramps == 2
    np.testing.assert_allclose(driver.sent[-1][0], [.1, .2])
    control.update_target(None, [], now[0])
    assert control.read()['status'] == 'controlling' and driver.releases == 0
    assert control.read()['control_mode'] == 'hold'


@pytest.mark.parametrize('failure', ['input_timeout','invalid_frame','feedback','heartbeat'])
def test_hold_keeps_watchdogs_and_invalid_frame_stop(setup, failure):
    control, driver, now = setup
    control.update_target(None, [], now[0]);control.start('page')
    if failure == 'input_timeout':
        now[0] += .7;control.heartbeat('page')
    elif failure == 'invalid_frame':
        control.update_target(None, [], now[0], input_valid=False)
    elif failure == 'feedback':
        driver.age = 1
    else:
        now[0] += 2;control.update_target(None, [], now[0])
    control.tick()
    assert control.read()['status'] in ('connected','fault')
    assert driver.releases+driver.closes > 0 and driver.sent == []
    assert control.read()['control_mode'] is None


def test_hold_rejects_invalid_measured_positions(setup):
    control, driver, now = setup
    control.update_target(None, [], now[0]);driver.measured[:] = float('nan')
    with pytest.raises(ValueError, match='实测'):
        control.start('page')
    assert control.read()['status'] == 'connected' and driver.sent == []


@pytest.mark.parametrize('failure', ['tracking_timeout', 'heartbeat', 'feedback', 'send'])
def test_faults_stop_and_do_not_automatically_resume(setup, failure):
    control, driver, now = setup
    target(control, now)
    control.start('page')
    if failure == 'tracking_timeout':
        now[0] += .7
        control.heartbeat('page')
    elif failure == 'missing_hand':
        control.update_target(None, [], now[0])
    elif failure == 'heartbeat':
        now[0] += 2
        target(control, now)
    elif failure == 'feedback':
        driver.age = 1
    else:
        driver.fail_send = True
    control.tick()
    assert control.read()['status'] in ('connected', 'fault')
    assert driver.releases + driver.closes > 0
    target(control, now)
    control.heartbeat('page')
    driver.age = .01
    driver.fail_send = False
    control.tick()
    assert driver.sent == []


def test_other_tab_cannot_take_control_or_keep_owner_alive(setup):
    control, driver, now = setup
    target(control, now)
    control.start('owner')
    with pytest.raises(ValueError, match='另一页面'):
        control.start('other')
    now[0] += 2
    target(control, now)
    control.heartbeat('other')
    control.tick()
    assert driver.releases == 1


def test_owner_heartbeat_keeps_control_with_fresh_tracking(setup):
    control, driver, now = setup
    target(control, now)
    control.start('owner')
    for _ in range(10):
        now[0] += .4
        target(control, now)
        control.heartbeat('owner')
        control.tick()
    assert len(driver.sent) == 10
    assert control.read()['status'] == 'controlling'


def test_nonfinite_target_stops_control(setup):
    control, driver, now = setup
    target(control, now)
    control.start('page')
    with pytest.raises(ValueError):
        control.update_target([float('nan')], ['a'], now[0])
    assert driver.releases == 1
    assert not control.read()['tracking_ready']


def test_disabled_never_constructs_driver():
    def factory():
        pytest.fail('Disabled mode constructed a hardware driver')
    control = ShowcaseHardware(factory, enabled=False, disabled_reason='本次启动已禁用实物', start_worker=False)
    with pytest.raises(ValueError):
        control.connect()
    control.close()


def test_cancel_pending_connection_cannot_arm_device():
    ready, unblock = threading.Event(), threading.Event()
    driver = Driver()
    def factory():
        ready.set()
        unblock.wait(timeout=1)
        return driver
    control = ShowcaseHardware(factory, start_worker=False)
    control.connect()
    assert ready.wait(1)
    control.disconnect()
    unblock.set()
    wait_for(lambda: driver.closes == 1)
    assert control.read()['status'] == 'disconnected' and driver.sent == []
    control.close()


def test_http_control_and_same_origin_enforcement(setup):
    control, driver, now = setup
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(FrameStore(), control))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f'http://127.0.0.1:{server.server_port}'
    def request(action, origin=None):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        return urlopen(Request(address + '/api/hardware', data=json.dumps({'action': action, 'client': 'page'}).encode(), headers=headers))
    try:
        with pytest.raises(HTTPError) as denied:
            request('start', 'https://unrelated.example')
        assert denied.value.code == 403
        with pytest.raises(HTTPError) as no_input:
            request('start')
        assert no_input.value.code == 409
        target(control, now)
        with request('start', address) as r:
            assert json.load(r)['status'] == 'controlling'
        with urlopen(address + '/api/state') as r:
            assert json.load(r)['hardware']['status'] == 'controlling'
        with request('stop', address) as r:
            assert json.load(r)['status'] == 'connected'
        assert driver.releases == 1
    finally:
        server.shutdown()
        server.server_close()


def test_watchdog_runs_without_frame_loop_or_http_requests():
    driver = Driver()
    control = ShowcaseHardware(lambda: driver, heartbeat_timeout=.06,
                               tracking_timeout=1, command_hz=100)
    try:
        control.connect()
        wait_for(lambda: control.read()['status'] == 'connected')
        control.update_target([.1], ['a'], time.monotonic())
        control.start('page')
        wait_for(lambda: driver.releases == 1)
        assert control.read()['status'] == 'connected'
        assert '离线' in control.read()['message']
    finally:
        control.close()


def test_missing_hand_holds_measured_snapshot_until_exactly_30_seconds(setup):
    control,driver,now=setup
    target(control,now);control.start('page');control.tick()
    driver.measured[:]=[.5,.6]
    control.update_target(None,[],now[0]);start=now[0]
    for elapsed in (0,.5,5,15,29,29.999):
        now[0]=start+elapsed
        control.update_target(None,[],now[0]);control.heartbeat('page');control.tick()
        assert control.read()['status']=='controlling' and driver.releases==0
        np.testing.assert_allclose(driver.sent[-1][0],[.5,.6])
        driver.measured[:]=[.8,.9]
    now[0]=start+30
    control.update_target(None,[],now[0]);control.tick()
    assert control.read()['status']=='connected' and driver.releases==1
    target(control,now);control.heartbeat('page');control.tick()
    assert control.read()['status']=='connected'


def test_reacquisition_resets_missing_hand_timer(setup):
    control,driver,now=setup
    target(control,now);control.start('page')
    control.update_target(None,[],now[0]);now[0]+=29
    target(control,now);control.heartbeat('page');control.tick()
    assert control.read()['control_mode']=='tracking'
    assert control.read()['hand_missing_seconds'] is None
    now[0]+=1;control.update_target(None,[],now[0]);now[0]+=29
    control.update_target(None,[],now[0]);control.heartbeat('page');control.tick()
    assert control.read()['status']=='controlling' and driver.releases==0
    assert control.read()['hand_loss_remaining_s']==1


def test_hand_returning_after_timeout_cannot_auto_resume(setup):
    control,driver,now=setup
    target(control,now);control.start('page');control.update_target(None,[],now[0])
    now[0]+=30.01
    target(control,now);control.heartbeat('page');control.tick()
    assert control.read()['status']=='connected' and driver.releases==1 and driver.sent==[]


def test_no_hand_start_uses_30_second_timer_too(setup):
    control,driver,now=setup
    control.update_target(None,[],now[0]);control.start('page')
    assert control.read()['hand_loss_remaining_s']==30
    now[0]+=30;control.update_target(None,[],now[0]);control.tick()
    assert driver.releases==1 and control.read()['status']=='connected'
