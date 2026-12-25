import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from hand_ema import HandEMA


class EMATests(unittest.TestCase):
    def test_live_alpha_changes_next_output_without_resetting_history(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'config.json'
            ema=HandEMA(.5)
            ema.update(torch.zeros(21,3),True,0)
            path.write_text(json.dumps({'input':{'ema_alpha':.2}}))
            ema.refresh_config(path,.1)
            actual,_=ema.update(torch.ones(21,3),True,.1)
            torch.testing.assert_close(actual,torch.full((21,3),.2))
            path.write_text('{invalid')
            ema.refresh_config(path,.21)
            self.assertEqual(ema.alpha,.2)
            path.write_text(json.dumps({'input':{'ema_alpha':0}}))
            ema.refresh_config(path,.32)
            self.assertEqual(ema.alpha,.2)
            path.write_text(json.dumps({'input':{'ema_alpha':1}}))
            ema.refresh_config(path,.43)
            actual,_=ema.update(torch.ones(21,3),True,.43)
            torch.testing.assert_close(actual,torch.ones(21,3))

    def test_independent_sides_and_first_frame(self):
        ema = HandEMA(alpha=0.25)
        first = torch.ones(21, 3)
        a, cam = ema.update(first, True, 0, torch.tensor([0., 0., 2.]))
        torch.testing.assert_close(a, first)
        # Neither input nor returned values may mutate stored history.
        a.zero_()
        first.zero_()
        left, _ = ema.update(torch.full((21, 3), 10.), False, 0.1)
        torch.testing.assert_close(left, torch.full((21, 3), 10.))
        right, cam = ema.update(torch.full((21, 3), 5.), True, 0.2,
                                torch.tensor([4., 0., 6.]))
        torch.testing.assert_close(right, torch.full((21, 3), 2.))
        torch.testing.assert_close(cam, torch.tensor([1., 0., 3.]))

    def test_invalid_observations_and_timeout(self):
        ema = HandEMA(alpha=0.5, reset_after=0.5)
        ema.update(torch.zeros(21, 3), True, 0)
        self.assertIsNone(ema.update(torch.full((21, 3), float('nan')), True, 0.3))
        self.assertIsNone(ema.update(torch.zeros(21, 3), True, 0.4,
                                     torch.tensor([0., 0., float('inf')])))
        actual, _ = ema.update(torch.ones(21, 3), True, 0.6)
        torch.testing.assert_close(actual, torch.ones(21, 3))
        ema.expire(1.2)
        self.assertEqual(ema.state, {})

    def test_disabled_and_parameter_validation(self):
        ema = HandEMA(alpha=1)
        ema.update(torch.zeros(21, 3), True, 0)
        actual, _ = ema.update(torch.ones(21, 3), True, 0.1)
        torch.testing.assert_close(actual, torch.ones(21, 3))
        for alpha in (0, -1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                HandEMA(alpha=alpha)
        for reset in (0, -1, float('inf')):
            with self.assertRaises(ValueError):
                HandEMA(reset_after=reset)
