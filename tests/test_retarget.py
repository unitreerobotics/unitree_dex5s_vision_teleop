"""Regression tests for Dex5-S contact targets and real URDF gradients."""

from itertools import combinations

import numpy as np
import pytest

from retarget import Retargeter
from retarget.kinematics import MODEL


@pytest.fixture
def pipeline():
    return Retargeter(
        {"robot": {"type": MODEL}, "retarget": {"inter_tip_scaling": 1.5}}
    )


@pytest.fixture
def points():
    hand = np.zeros((21, 3))
    fingers = hand[1:].reshape(5, 4, 3)
    fingers[:, :, 0] = np.arange(-2, 3)[:, None] * 0.021
    fingers[:, :, 1] = [-0.055, -0.085, -0.103, -0.12]
    hand[4] = [-0.012, -0.11, 0.01]
    hand[16, 0] = 0.03
    return hand


def test_all_ten_contact_vectors(pipeline, points):
    target = pipeline.mapper.build(points)
    expected = [(b - a) * 150 for a, b in combinations(points[4::4], 2)]
    np.testing.assert_allclose(target.pairs, expected)
    np.testing.assert_allclose(target.posture[:, -1], points[4::4] * 100)
    np.testing.assert_allclose(target.pinch, [0.7, 0.7, 0.7, 0, 0])


def test_only_active_pairs_affect_cost(pipeline, points):
    solver = pipeline.optimizer
    target = pipeline.mapper.build(points)
    q = solver.neutral_qpos
    cost, grad = solver.evaluate(q, target)
    # Ring and pinky remain open.
    target.pairs[-1] += 1
    new_cost, new_grad = solver.evaluate(q, target)
    assert new_cost == cost
    np.testing.assert_array_equal(grad, new_grad)
    # Index and middle participate in the same pinch.
    target.pairs[4] += 1
    assert solver.evaluate(q, target)[0] != cost


def test_analytical_gradient_matches_finite_difference(pipeline, points):
    solver = pipeline.optimizer
    target = pipeline.mapper.build(pipeline.mapper.transform(points))
    solver.previous = solver.neutral_qpos
    q = solver.robot.joint_limits.mean(axis=1)
    _, actual = solver.evaluate(q, target)
    eps = 1e-6
    expected = [
        (solver.evaluate(q + d, target)[0] - solver.evaluate(q - d, target)[0])
        / (2 * eps)
        for d in np.eye(22) * eps
    ]
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-6)


def test_filter_reset_and_invalid_frames(pipeline, points):
    first = pipeline.retarget(points)
    for bad in (points[:-1], points * np.nan, np.zeros_like(points)):
        with pytest.raises(ValueError):
            pipeline.retarget(bad)
    moved = points.copy()
    moved[4, 0] -= 0.06
    output, info = pipeline.retarget_verbose(moved)
    np.testing.assert_allclose(output, first + 0.2 * (info["qpos_unfiltered"] - first))
    pipeline.reset()
    np.testing.assert_array_equal(pipeline.retarget(points), first)


def test_removed_modes_are_rejected():
    config = {"robot": {"type": MODEL}}
    with pytest.raises(ValueError, match="optimizer"):
        Retargeter({**config, "optimizer": {"type": "KeyVectorOptimizer"}})
    with pytest.raises(ValueError, match="contact"):
        Retargeter({**config, "retarget": {"link_contact": {"enabled": True}}})
