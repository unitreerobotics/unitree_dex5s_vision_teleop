import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from showcase.camera_control import CameraControl, exposure_control


class CameraSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='camera settings ')
        self.path=Path(self.temp.name)/'config.json'
        self.path.write_text(json.dumps({'input':{'camera':'0','width':640},'hardware':{'allow':True}}))
        self.calls=[]
        calls=self.calls
        class Hardware:
            def stop(self): calls.append('stop')
            def disconnect(self): calls.append('disconnect')
        self.hardware=Hardware()
        self.inventory=patch('showcase.camera_control.list_cameras',return_value=[
            {'id':'0','selectable':False}, {'id':'4','selectable':True}, {'id':'8','selectable':True}])
        self.inventory.start()

    def tearDown(self):
        self.inventory.stop();self.temp.cleanup()

    def test_ema_changes_persist_without_camera_restart_or_hardware_calls(self):
        control=CameraControl(self.path,'live')
        for strength,alpha in ((80,.2),(0,1),(99,.01),(50,.5)):
            self.assertEqual(control.set_ema(strength)['alpha'],alpha)
            self.assertEqual(json.loads(self.path.read_text())['input']['ema_alpha'],alpha)
            self.assertFalse(control.switching())
        self.assertEqual(self.calls,[])
        for value in (-1,100,50.5,True,'50',None):
            with self.assertRaises(ValueError):control.set_ema(value)
        self.assertEqual(CameraControl(self.path,'video').set_ema(75)['alpha'],.25)
        with self.assertRaises(ValueError):CameraControl(None,'live').set_ema(50)

    def test_confidence_changes_persist_without_restart_and_reject_invalid_values(self):
        control=CameraControl(self.path,'live')
        for value in (.01,.75,1,.3):
            self.assertEqual(control.set_confidence(value)['value'],value)
            self.assertEqual(json.loads(self.path.read_text())['input']['confidence'],value)
            self.assertFalse(control.switching())
        self.assertEqual(self.calls,[])
        for value in (0,-1,1.01,float('nan'),float('inf'),True,'0.5',None):
            with self.assertRaises(ValueError):control.set_confidence(value)
        self.assertEqual(CameraControl(self.path,'video').set_confidence(.5)['value'],.5)
        with self.assertRaises(ValueError):CameraControl(None,'live').set_confidence(.5)

    def test_switch_releases_hardware_and_persists_selection(self):
        cameras=CameraControl(self.path,'live')
        result=cameras.select('4',self.hardware)
        self.assertEqual(self.calls,['stop','disconnect'])
        self.assertEqual(result['status'],'switching')
        saved=json.loads(self.path.read_text())
        self.assertEqual(saved['input']['camera'],'4')
        self.assertEqual(saved['input']['width'],640)
        self.assertTrue(saved['hardware']['allow'])
        reopened=CameraControl(self.path,'live')
        self.assertEqual(reopened.active,'4')
        self.assertFalse(reopened.switching())

    def test_current_camera_can_be_reopened_after_failure(self):
        cameras=CameraControl(self.path,'live')
        cameras.select('4')
        current=CameraControl(self.path,'live')
        current.select('4',self.hardware)
        self.assertTrue(current.switching())
        self.assertEqual(self.calls,['stop','disconnect'])

    def test_hot_switch_accepts_only_frames_from_requested_camera_and_revision(self):
        control=CameraControl(self.path,'live')
        before={'input_camera':'0','input_camera_revision':None}
        self.assertTrue(control.accept_frame(before))
        control.select('4',self.hardware)
        revision=json.loads(self.path.read_text())['input']['camera_revision']
        self.assertFalse(control.accept_frame(before))
        self.assertFalse(control.accept_frame({'input_camera':'4','input_camera_revision':'old'}))
        self.assertEqual(control.active,'0')
        self.assertTrue(control.accept_frame({'input_camera':'4','input_camera_revision':revision}))
        self.assertFalse(control.switching());self.assertEqual(control.active,'4')
        control.select('4',self.hardware)
        self.assertFalse(control.accept_frame({'input_camera':'4','input_camera_revision':revision}))

    def test_failed_requested_camera_is_visible_while_active_camera_is_old(self):
        status=Path(self.temp.name)/'status.json';control=CameraControl(self.path,'live',status)
        control.select('4')
        revision=json.loads(self.path.read_text())['input']['camera_revision']
        status.write_text(json.dumps({'camera':'4','camera_revision':revision,'status':'failed','message':'USB unavailable'}))
        self.assertEqual(control.read()['status'],'failed')
        self.assertEqual(control.read()['message'],'USB unavailable')

    def test_depth_and_arbitrary_paths_are_rejected_without_control_or_config_changes(self):
        cameras=CameraControl(self.path,'live')
        before=self.path.read_text()
        for value in ('0','999','/dev/video4','../file',4):
            with self.assertRaises(ValueError): cameras.select(value,self.hardware)
        self.assertEqual(self.path.read_text(),before)
        self.assertEqual(self.calls,[])

    def test_video_does_not_change_camera(self):
        before=self.path.read_text()
        with self.assertRaises(ValueError):
            CameraControl(self.path,'video').select('4',self.hardware)
        self.assertEqual(self.path.read_text(),before)
        self.assertEqual(self.calls,[])

    def test_brightness_reset_delegates_device_default_and_rejects_stale_camera(self):
        self.path.write_text(json.dumps({'input':{'camera':'4'}}))
        status=Path(self.temp.name)/'status.json'
        status.write_text(json.dumps({'camera':'4','status':'ready'}))
        camera=CameraControl(self.path,'live',status)
        with patch('showcase.camera_control.brightness_control',return_value={'value':0,'default':0}) as control:
            camera.set_brightness('4',16)
            control.assert_called_with('4',16,False)
            camera.set_brightness('4',reset=True)
            control.assert_called_with('4',None,True)
            count=control.call_count
            for target,value in [('8',16),('4',None),('4',True),('4',1.5)]:
                with self.assertRaises(ValueError): camera.set_brightness(target,value)
            self.assertEqual(control.call_count,count)
            camera.select('8')
            with self.assertRaises(ValueError): camera.set_brightness('4',16)
            self.assertEqual(control.call_count,count)

    def test_brightness_not_available_in_video(self):
        with patch('showcase.camera_control.brightness_control') as control:
            camera=CameraControl(self.path,'video')
            self.assertFalse(camera.brightness()['supported'])
            with self.assertRaises(ValueError): camera.set_brightness('0',10)
            control.assert_not_called()

    def test_exposure_rejects_stale_camera_and_invalid_parameters(self):
        self.path.write_text(json.dumps({'input':{'camera':'4'}}))
        status=Path(self.temp.name)/'status.json';status.write_text(json.dumps({'camera':'4','status':'ready'}))
        camera=CameraControl(self.path,'live',status)
        with patch('showcase.camera_control.exposure_control',return_value={'supported':True}) as control:
            camera.set_exposure('4','auto',enabled=False)
            control.assert_called_with('4','auto',None,False)
            camera.set_exposure('4','set',value=100)
            camera.set_exposure('4','reset')
            count=control.call_count
            for args in [('8','set',100,None),('4','set',1.5,None),('4','auto',None,1),('4','unknown',None,None)]:
                with self.assertRaises(ValueError): camera.set_exposure(*args)
            self.assertEqual(control.call_count,count)
            camera.select('8')
            with self.assertRaises(ValueError): camera.set_exposure('4','set',100)
            self.assertEqual(control.call_count,count)

    def test_exposure_reset_restores_old_settings_if_default_write_fails(self):
        state={'camera':'4','min':1,'max':10000,'step':1,'default':166,'value':100,
               'auto_value':3,'auto_default':3,'resettable':True}
        writes=[]
        def write(fd,identity,value):
            writes.append((identity,value))
            if identity==0x009a0902 and value==166: raise OSError('device rejected default')
        with patch('showcase.camera_control.os.open',return_value=9),patch('showcase.camera_control.os.close'), \
             patch('showcase.camera_control._exposure_state',return_value=(state,{'default':3},3,1)), \
             patch('showcase.camera_control._query_control',return_value={'flags':0}), \
             patch('showcase.camera_control._write_control',side_effect=write):
            with self.assertRaisesRegex(ValueError,'device rejected default'):
                exposure_control('4','reset')
        self.assertIn((0x009a0902,100),writes)
        self.assertEqual(writes[-1],(0x009a0901,3))

    def test_exposure_manual_request_does_not_override_automatic_mode(self):
        state={'min':1,'max':10000,'step':1,'auto_enabled':True}
        with patch('showcase.camera_control.os.open',return_value=9),patch('showcase.camera_control.os.close'), \
             patch('showcase.camera_control._exposure_state',return_value=(state,{},3,1)), \
             patch('showcase.camera_control._write_control') as write:
            with self.assertRaisesRegex(ValueError,'先关闭自动曝光'):
                exposure_control('4','set',100)
            write.assert_not_called()


if __name__=='__main__': unittest.main()
