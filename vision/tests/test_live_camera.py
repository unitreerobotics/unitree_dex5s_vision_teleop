import json
from unittest.mock import patch

import numpy as np

from live_camera import LiveCamera


def test_live_switch_reopen_failure_and_recovery_without_model_restart(tmp_path):
    path=tmp_path/'config.json';status=tmp_path/'status.json';now=[1.0];handles=[]
    def select(camera,revision):
        path.write_text(json.dumps({'input':{'camera':camera,'camera_revision':revision}}))
        now[0]+=1
    class Capture:
        def __init__(self,source):self.source=int(str(source).removeprefix("/dev/video"));self.released=False;handles.append(self)
        def isOpened(self):return self.source!=8
        def set(self,*args):pass
        def read(self):return True,np.full((10,10,3),self.source,dtype=np.uint8)
        def release(self):self.released=True
    select('4','a')
    with patch('live_camera.cv2.VideoCapture',Capture),patch('live_camera.time.monotonic',side_effect=lambda:now[0]):
        camera=LiveCamera(path,status,'4',640,480,30)
        ok,frame=camera.read();assert ok and frame[0,0,0]==4
        assert camera.generation==1
        select('6','b');ok,frame=camera.read()
        assert ok and frame[0,0,0]==6 and handles[0].released
        assert camera.metadata()=={'input_camera':'6','input_camera_revision':'b'}
        assert camera.generation==2
        select('6','c');assert camera.read()[0] and handles[1].released
        assert camera.generation==3
        select('8','d');assert not camera.read()[0]
        assert json.loads(status.read_text())['status']=='failed'
        select('4','e');assert camera.read()[0]
        assert camera.generation==4
        select("/dev/video6","f");assert camera.read()[0]
        assert camera.metadata()["input_camera"]=="/dev/video6"
        camera.release();assert all(c.released for c in handles)
