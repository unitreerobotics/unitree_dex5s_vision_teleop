import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
from runtime_tuning import RuntimeTuning


class RuntimeTuningTests(unittest.TestCase):
    def test_updates_both_parameters_between_frames_and_keeps_last_good_values(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'settings.json';tuning=RuntimeTuning(.5,.3)
            path.write_text(json.dumps({'input':{'ema_alpha':.2,'confidence':.75}}))
            tuning.refresh(path,1)
            self.assertEqual((tuning.alpha,tuning.confidence),(.2,.75))
            path.write_text(json.dumps({'input':{'confidence':1}}))
            tuning.refresh(path,1.01);self.assertEqual(tuning.confidence,.75)
            tuning.refresh(path,1.2);self.assertEqual(tuning.confidence,1)
            for invalid in (True,0,-1,1.1,float('nan'),'0.3'):
                path.write_text(json.dumps({'input':{'confidence':invalid}}))
                tuning.refresh(path,tuning.checked_at+.2);self.assertEqual(tuning.confidence,1)
            path.write_text('{invalid');tuning.refresh(path,tuning.checked_at+.2)
            self.assertEqual((tuning.alpha,tuning.confidence),(.2,1))
