import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('demo',ROOT/'scripts/demo.py')
demo=importlib.util.module_from_spec(spec);spec.loader.exec_module(demo)


class LauncherTests(unittest.TestCase):
    def test_explicit_gains_are_forwarded_and_old_configs_still_work(self):
        self.config['hardware'].update(large_motor_kp=.2,large_motor_kd=0,small_motor_kp=.3,small_motor_kd=.01)
        command=demo.commands(self.config,'live')[0]['command']
        for name,value in [('large-motor-kp','.2'),('large-motor-kd','0'),('small-motor-kp','.3'),('small-motor-kd','.01')]:
            self.assertEqual(float(command[command.index('--dex5s-'+name)+1]),float(value))
        for name in ('large_motor_kp','large_motor_kd','small_motor_kp','small_motor_kd'):
            self.config['hardware'].pop(name,None)
        self.config['hardware']['gain_scale']=.1
        command=demo.commands(self.config,'live')[0]['command']
        self.assertNotIn('--dex5s-large-motor-kp',command)
        self.assertEqual(float(command[command.index('--dex5s-gain-scale')+1]),.1)

    def test_invalid_gains_are_rejected_before_starting_processes(self):
        for value in (-1,float('nan'),float('inf'),True,'0.2',None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError,'hardware.large_motor_kp'):
                    demo.hardware_gain_args({'large_motor_kp':value})

    def test_camera_probe_tolerates_initial_empty_frame_and_releases_device(self):
        class Capture:
            def __init__(self):
                self.released=False
                self.frames=iter([(False,None),(True,SimpleNamespace(ndim=3,shape=(480,640,3)))])
            def isOpened(self): return True
            def set(self,*args): pass
            def read(self): return next(self.frames)
            def release(self): self.released=True
        capture=Capture()
        cv2=SimpleNamespace(VideoCapture=lambda source:capture,CAP_PROP_FRAME_WIDTH=3,CAP_PROP_FRAME_HEIGHT=4)
        with patch.dict(sys.modules,{'cv2':cv2}),patch('time.sleep'):
            exec(demo.camera_probe_code('/dev/video4',640,480),{})
        self.assertTrue(capture.released)

    def setUp(self):
        gpu = patch.object(demo, 'cuda_available', return_value=True)
        self.cuda = gpu.start()
        self.addCleanup(gpu.stop)
        self.temp=tempfile.TemporaryDirectory(prefix='exhibition paths ')
        self.old=demo.ROOT
        demo.ROOT=Path(self.temp.name)
        self.config=json.loads((ROOT/'config/exhibition.json').read_text())
        p=demo.ROOT/'envs/runtime/bin/python'
        p.parent.mkdir(parents=True);p.write_text('placeholder');p.chmod(0o755)

    def tearDown(self):
        demo.ROOT=self.old;self.temp.cleanup()

    def test_paths_relocate_and_preserve_spaces_without_shell(self):
        children=demo.commands(self.config,'live')
        self.assertEqual(children[0]['cwd'],demo.ROOT)
        self.assertEqual(children[0]['command'][1:3],['-m','showcase.server'])
        self.assertIn(str(demo.ROOT/'config/retarget.yaml'),children[0]['command'])
        self.assertEqual(children[1]['name'],'vision')
        self.assertEqual(children[1]['cwd'],demo.ROOT)
        self.assertIn(str(demo.ROOT/'vision/vision_runner.py'),children[1]['command'])
        self.assertIn('--backend',children[1]['command'])
        self.assertIn('hamer',children[1]['command'])
        self.assertIn(str(demo.ROOT/'vision'),children[1]['env']['PYTHONPATH'])
        for child in children:
            self.assertEqual(child['env']['PYTHONDONTWRITEBYTECODE'],'1')
            self.assertEqual(child['env']['PYTHONNOUSERSITE'],'1')
            self.assertIn(str(demo.ROOT/'third_party/unitree_sdk2_python'),child['env']['PYTHONPATH'])

    def test_no_cuda_falls_back_before_model_checks(self):
        self.cuda.return_value = False
        for mode in ('live', 'video'):
            child = demo.commands(self.config, mode)[1]
            self.assertEqual(child['backend'], 'mediapipe')
            self.assertNotIn('--hamer-dir', child['command'])
        self.assertEqual(self.config['input']['backend'], 'hamer')

    def test_skip_gpu_probe_for_explicit_cpu(self):
        self.config['input']['device'] = 'cpu'
        self.assertEqual(demo.commands(self.config, 'live')[1]['backend'], 'mediapipe')
        self.cuda.assert_not_called()

    def test_mediapipe_hamer_backends_build_expected_commands(self):
        self.config['input']['backend']='mediapipe'
        children=demo.commands(self.config,'live')
        self.assertEqual(children[1]['name'],'vision')
        self.assertEqual(children[1]['command'][children[1]['command'].index('--backend')+1],'mediapipe')

        self.cuda.assert_not_called()
        self.config['input']['backend']='hamer'
        self.config['input']['hamer_trt']='models/hamer_fp16.engine'
        children=demo.commands(self.config,'live')
        self.assertEqual(children[1]['name'],'vision')
        self.assertEqual(children[1]['command'][children[1]['command'].index('--backend')+1],'hamer')
        cmd = children[1]['command']
        self.assertIn('--hamer-dir', cmd)
        self.assertIn(str(demo.ROOT/'models/hamer_fp16.engine'), cmd)

    def test_video_never_allow_hardware(self):
        self.config['input']['video']='sample.mp4'
        self.assertIn('--no-hardware',demo.commands(self.config,'video')[0]['command'])
        self.assertIn(str(demo.ROOT/'sample.mp4'),demo.commands(self.config,'video')[1]['command'])

    def test_live_still_requires_web_start_and_supports_explicit_disable(self):
        self.assertNotIn('--no-hardware',demo.commands(self.config,'live')[0]['command'])
        self.assertIn('--no-hardware',demo.commands(self.config,'live',True)[0]['command'])
        self.config['hardware']['allow']=False
        self.assertIn('--no-hardware',demo.commands(self.config,'live')[0]['command'])

    def test_compiled_entries_keep_hardware_isolation_and_paths(self):
        self.config['compiled_modules']=True
        for mode in ('video','live'):
            children=demo.commands(self.config,mode,True)
            self.assertIn('--no-hardware',children[0]['command'])
            self.assertEqual(children[0]['command'][1],'-c')
            self.assertIn('server.main()',children[0]['command'][2])
            self.assertIn('from showcase import server',children[0]['command'][2])
            self.assertFalse(any('dex5_lonicera' in arg for child in children for arg in child['command']))
            self.assertIn('vision_runner.main()',children[1]['command'][2])

    def test_process_identity_distinguishes_reused_or_missing_pid(self):
        self.assertIsNotNone(demo.process_stamp(os.getpid()))
        self.assertIsNone(demo.process_stamp(999999999))

    def test_hand_selection_supports_left_and_right(self):
        for hand in ('left', 'right'):
            self.config['retarget']['hand'] = hand
            children = demo.commands(self.config, 'live')
            self.assertEqual(children[0]['command'][children[0]['command'].index('--hand') + 1], hand)
            self.assertEqual(children[1]['command'][children[1]['command'].index('--hand') + 1], hand)


if __name__=='__main__':
    unittest.main()
