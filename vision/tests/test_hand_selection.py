import unittest

import torch

from hand_selection import select_nearest_hands


class SelectionTests(unittest.TestCase):
    def test_nearest_per_side_above_threshold(self):
        joints = torch.zeros(6, 21, 3)
        translations = torch.tensor([[0., 0., 3.], [0., 0., 1.], [0., 0., .2],
                                     [0., 0., 2.], [0., 0., .8], [0., 0., .1]])
        sides = torch.tensor([1., 1., 1., 0., 0., 0.])
        scores = torch.tensor([.99, .6, .2, .95, .7, .5])
        # Nearest right/left below or exactly at the threshold are excluded.
        self.assertEqual(select_nearest_hands(joints, translations, sides, scores, .5), [4, 1])

    def test_euclidean_distance_includes_wrist_and_left_mirror(self):
        joints = torch.zeros(4, 21, 3)
        joints[0, 0, 0] = 2
        joints[2, 0, 0] = 1
        translations = torch.tensor([[0., 0., .5], [0., 0., 1.],
                                     [1., 0., 1.], [0., 0., 1.5]])
        sides = torch.tensor([1., 1., 0., 0.])
        scores = torch.ones(4)
        self.assertEqual(select_nearest_hands(joints, translations, sides, scores, .3), [2, 1])

    def test_invalid_candidates_and_distance_ties(self):
        joints = torch.zeros(5, 21, 3)
        joints[0, 8, 0] = float('nan')
        translations = torch.tensor([[0., 0., .1], [0., 0., -1.],
                                     [0., 0., float('inf')], [0., 0., 1.], [0., 0., 1.]])
        sides = torch.ones(5)
        scores = torch.tensor([1., 1., 1., .6, .8])
        self.assertEqual(select_nearest_hands(joints, translations, sides, scores, .3), [4])
        self.assertEqual(select_nearest_hands(joints, translations, sides, scores, 1), [])


if __name__ == '__main__':
    unittest.main()
