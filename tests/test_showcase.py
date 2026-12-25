"""Hardware-free checks for synchronized showcase transport and wrist anchoring."""
import base64
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from showcase.server import FrameStore, make_handler, validate_frame
from vision.showcase_stream import ShowcaseStreamer
from showcase.camera_control import CameraControl


def payload():
    _, image = cv2.imencode('.jpg', np.zeros((30, 40, 3), np.uint8))
    points = np.arange(63).reshape(21, 3) / 1000
    return dict(frame_id=7, camera=base64.b64encode(image).decode(),
                hands=[dict(side='right', points=points.tolist())])


def test_wrist_is_fixed_without_changing_bone_vectors():
    p = payload()
    original = np.array(p['hands'][0]['points'])
    result = validate_frame(p)
    anchored = np.array(result['hands'][0]['points'])
    np.testing.assert_allclose(anchored[0], 0)
    np.testing.assert_allclose(np.diff(anchored, axis=0), np.diff(original, axis=0))
    assert result['frame_id'] == 7


@pytest.mark.parametrize('bad', ['nan', 'shape', 'side', 'image'])
def test_rejects_invalid_frame(bad):
    p = payload()
    if bad == 'nan':
        p['hands'][0]['points'][4][2] = float('nan')
    elif bad == 'shape':
        p['hands'][0]['points'].pop()
    elif bad == 'side':
        p['hands'][0]['side'] = 'unknown'
    else:
        p['camera'] = base64.b64encode(b'not an image').decode()
    with pytest.raises(ValueError):
        validate_frame(p)


def test_empty_hands_and_stale_state():
    p = payload()
    p['hands'] = []
    frame = validate_frame(p)
    store = FrameStore()
    store.publish({**frame, 'status': 'no_hand'})
    assert store.read()['status'] == 'no_hand'
    frame['received_at'] -= 2
    store.publish({**frame, 'status': 'live'})
    assert store.read()['status'] == 'stale'


def test_queue_keeps_latest_frame():
    store = FrameStore()
    store.submit({'frame_id': 1})
    store.submit({'frame_id': 2})
    assert store.pending.get_nowait()['frame_id'] == 2


def test_camera_api_rejects_cross_origin_and_persists_valid_choice(tmp_path, monkeypatch):
    path=tmp_path/'config.json'
    path.write_text(json.dumps({'input':{'camera':'0'}}))
    monkeypatch.setattr('showcase.camera_control.list_cameras',lambda:[
        {'id':'0','selectable':False}, {'id':'4','selectable':True}])
    cameras=CameraControl(path,'live')
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(FrameStore(),cameras=cameras))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    address=f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(address+'/api/cameras') as response:
            assert len(json.load(response)['devices'])==2
        request=Request(address+'/api/camera',data=b'{"camera":"4"}',headers={
            'Content-Type':'application/json','Origin':'http://other.example'})
        with pytest.raises(HTTPError) as error: urlopen(request)
        assert error.value.code==403
        assert cameras.selected()=='0'
        request=Request(address+'/api/camera',data=b'{"camera":"0"}',headers={'Content-Type':'application/json'})
        with pytest.raises(HTTPError) as error: urlopen(request)
        assert error.value.code==409
        request=Request(address+'/api/camera',data=b'{"camera":"4"}',headers={'Content-Type':'application/json'})
        with urlopen(request) as response: assert json.load(response)['status']=='switching'
        assert cameras.selected()=='4'
    finally:
        server.shutdown();server.server_close()


def test_brightness_http_set_and_device_default_reset(tmp_path, monkeypatch):
    config=tmp_path/'config.json';config.write_text(json.dumps({'input':{'camera':'4'}}))
    status=tmp_path/'status.json';status.write_text(json.dumps({'camera':'4','status':'ready'}))
    current=[7]
    def brightness(camera,value=None,reset=False):
        if reset: current[0]=7
        elif value is not None: current[0]=value
        return dict(camera=camera,supported=True,writable=True,min=0,max=20,step=1,default=7,value=current[0])
    monkeypatch.setattr('showcase.camera_control.brightness_control',brightness)
    cameras=CameraControl(config,'live',status)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(FrameStore(),cameras=cameras))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    address=f'http://127.0.0.1:{server.server_port}/api/camera/brightness'
    try:
        with urlopen(address) as response: assert json.load(response)['default']==7
        for payload,expected in [({'camera':'4','value':12},12),({'camera':'4','action':'reset'},7)]:
            request=Request(address,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urlopen(request) as response: assert json.load(response)['value']==expected
        request=Request(address,data=b'{"camera":"8","value":12}',headers={'Content-Type':'application/json'})
        with pytest.raises(HTTPError) as error: urlopen(request)
        assert error.value.code==409 and current[0]==7
        request=Request(address,data=b'{"camera":"4","value":12}',headers={'Content-Type':'application/json','Origin':'http://other.example'})
        with pytest.raises(HTTPError) as error: urlopen(request)
        assert error.value.code==403 and current[0]==7
    finally:
        server.shutdown();server.server_close()


def test_exposure_http_automatic_manual_and_reset(tmp_path, monkeypatch):
    config=tmp_path/'config.json';config.write_text(json.dumps({'input':{'camera':'6'}}))
    status=tmp_path/'status.json';status.write_text(json.dumps({'camera':'6','status':'ready'}))
    current={'auto':True,'value':166}
    def exposure(camera,action=None,value=None,enabled=None):
        if action=='set':
            if current['auto']: raise ValueError('请先关闭自动曝光')
            current['value']=value
        elif action=='auto': current['auto']=enabled
        elif action=='reset': current.update(auto=True,value=166)
        return dict(camera=camera,supported=True,auto_enabled=current['auto'],value=current['value'],default=166,unit_ms=.1)
    monkeypatch.setattr('showcase.camera_control.exposure_control',exposure)
    cameras=CameraControl(config,'live',status)
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(FrameStore(),cameras=cameras))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    address=f'http://127.0.0.1:{server.server_port}/api/camera/exposure'
    def post(payload):
        return urlopen(Request(address,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'}))
    try:
        with urlopen(address) as response: assert json.load(response)['auto_enabled']
        with pytest.raises(HTTPError) as error: post({'camera':'6','value':100})
        assert error.value.code==409 and current['value']==166
        with post({'camera':'6','action':'auto','enabled':False}) as response:
            assert json.load(response)['auto_enabled'] is False
        with post({'camera':'6','value':100}) as response:
            assert json.load(response)['value']==100
        with post({'camera':'6','action':'reset'}) as response:
            reset=json.load(response);assert reset['value']==166 and reset['auto_enabled']
        with pytest.raises(HTTPError) as error: post({'camera':'4','value':100})
        assert error.value.code==409 and current['value']==166
    finally:
        server.shutdown();server.server_close()


def test_sender_http_contract_and_left_hand_reflection():
    store = FrameStore()
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(store))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sender = ShowcaseStreamer(f'http://127.0.0.1:{server.server_port}')
    try:
        points = np.arange(63).reshape(21, 3) / 1000
        sender.send_frame(np.zeros((30, 40, 3), np.uint8), [(points, 0, .9)], 12)
        frame = store.pending.get(timeout=3)
        assert frame['frame_id'] == 12
        expected = points - points[0]
        expected[:, 0] *= -1
        np.testing.assert_allclose(frame['hands'][0]['points'], expected)
        store.publish({**frame, 'status': 'live'})
        with urlopen(f'http://127.0.0.1:{server.server_port}/api/state') as r:
            assert json.load(r)['frame_id'] == 12
        with urlopen(f'http://127.0.0.1:{server.server_port}/') as r:
            assert b'Dex5-S Vision Teleop' in r.read()
        request = Request(f'http://127.0.0.1:{server.server_port}/api/frame', data=b'{}', method='POST')
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 400
    finally:
        sender.close()
        server.shutdown()
        server.server_close()


def test_ema_http_persists_without_switching_and_reports_applied_value(tmp_path):
    config=tmp_path/'config.json';config.write_text(json.dumps({'input':{'camera':'4','ema_alpha':.5}}))
    cameras=CameraControl(config,'video');store=FrameStore()
    store.publish({'frame_id':1,'ema_alpha':.5,'received_at':time.monotonic()})
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(store,cameras=cameras))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    address=f'http://127.0.0.1:{server.server_port}'
    try:
        req=Request(address+'/api/ema',data=b'{"strength":80}',headers={'Content-Type':'application/json'})
        with urlopen(req) as response:assert json.load(response)['alpha']==.2
        assert not cameras.switching()
        with urlopen(address+'/api/state') as response:
            state=json.load(response);assert state['ema']['applied_alpha']==.5;assert state['ema']['alpha']==.2
        req=Request(address+'/api/ema',data=b'{"strength":100}',headers={'Content-Type':'application/json'})
        with pytest.raises(HTTPError) as error:urlopen(req)
        assert error.value.code==409
        req=Request(address+'/api/ema',data=b'{"strength":50}',headers={'Content-Type':'application/json','Origin':'http://other.example'})
        with pytest.raises(HTTPError) as error:urlopen(req)
        assert error.value.code==403
    finally:
        server.shutdown();server.server_close()


def test_explicit_gains_are_final_values_and_missing_fields_keep_legacy_scale():
    from types import SimpleNamespace
    from showcase.server import resolved_dex5s_gains
    args=SimpleNamespace(dex5s_gain_scale=.1,dex5s_large_motor_kp=.23,dex5s_large_motor_kd=0,
                         dex5s_small_motor_kp=.4,dex5s_small_motor_kd=.02)
    assert resolved_dex5s_gains(args)==dict(large_motor_kp=.23,large_motor_kd=0,small_motor_kp=.4,small_motor_kd=.02)
    args.dex5s_small_motor_kd=None
    assert resolved_dex5s_gains(args)['small_motor_kd']==pytest.approx(.01028)
    for value in (-1,float('nan'),float('inf')):
        args.dex5s_large_motor_kp=value
        with pytest.raises(ValueError,match='large_motor_kp'):resolved_dex5s_gains(args)


def test_three_mesh_cache_is_scoped_to_scene():
    from pathlib import Path
    from showcase.renderers.three_simulation import ThreeSimulation

    config = Path(__file__).resolve().parents[1] / 'config/retarget.yaml'
    left = ThreeSimulation(config, 'left')
    right = ThreeSimulation(config, 'right')
    spec = left.scene_spec()
    state = left.latest_three_state()
    assert spec['scene_id'] == state['scene_id']
    assert len(state['poses']) == len(spec['meshes']) > 0
    urls = {item['url'] for item in spec['meshes']}
    right_urls = {item['url'] for item in right.scene_spec()['meshes']}
    assert urls.isdisjoint(right_urls)

    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(FrameStore(), simulation=left))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(address + spec['meshes'][0]['url']) as response:
            assert response.read() == left.mesh_bytes(0)
        # A tab may still request the previous scene while the server restarts.
        for path in (right.scene_spec()['meshes'][0]['url'], '/api/sim/mesh/0'):
            with pytest.raises(HTTPError) as error:
                urlopen(address + path)
            assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_three_native_meshes_align_in_world_coordinates():
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    from showcase.renderers.three_simulation import ThreeSimulation

    config = Path(__file__).resolve().parents[1] / 'config/retarget.yaml'
    face = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])

    def centers(side):
        sim = ThreeSimulation(config, side)
        poses = sim.latest_three_state()['poses']
        result = {}
        for item, pose in zip(sim.scene_spec()['meshes'], poses):
            assert item['scale'] == [1, 1, 1]
            name = item['link'].removeprefix(side + '_')
            faces = np.frombuffer(sim.mesh_bytes(item['id']), dtype=face, offset=84)
            center = faces['vertices'].reshape(-1, 3).mean(axis=0, dtype=float)
            center = Rotation.from_quat(item['origin_quat']).apply(center) + item['origin_pos']
            result[name] = Rotation.from_quat(pose[3:]).apply(center) + pose[:3]
        return result

    left, right = centers('left'), centers('right')
    assert len(left) == 45 and left.keys() == right.keys()
    for link in left:
        # The thumb base has a different housing. Check digit placement after
        # FK, since the left and right mesh-local origins are asymmetric.
        tolerance = 0.005 if link == 'thumb_pitch_link' else 0.002
        assert np.linalg.norm(left[link] - right[link] * [1, -1, 1]) < tolerance, link
