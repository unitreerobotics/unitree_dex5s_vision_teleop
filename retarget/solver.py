"""Bounded, warm-started inverse kinematics for the Dex5-S."""

import logging

import nlopt
import numpy as np

from .kinematics import Dex5Hand
from .targets import END, START, Targets

# Convert FK rows grouped by joint type into finger chains.
CHAIN_ORDER = np.arange(15).reshape(3, 5).T.ravel()


class PoseSolver:
    def __init__(self, settings, side):
        self.robot = Dex5Hand(side)
        self.neutral_qpos = self.robot.neutral
        self.task_link_names = self.robot.tips
        self.previous = None
        self.damping = settings.get("norm_delta", 0.04)
        self.delta = settings.get("huber_delta", 2.0)
        self.direction_delta = settings.get("huber_delta_dir", 0.5)
        self.contact = settings.get("w_contact", 1.0)
        self.anchor = settings.get("w_tip_anchor", 0.2 * self.contact)
        self.pair = settings.get("w_tip_pair", 0.25 * self.contact)
        self.direction = settings.get("w_dir", 10.0)
        self.posture = settings.get("w_full_hand", 1.0)
        self.search = nlopt.opt(nlopt.LD_SLSQP, self.robot.model.nq)
        self.search.set_lower_bounds(self.robot.joint_limits[:, 0])
        self.search.set_upper_bounds(self.robot.joint_limits[:, 1])
        self.search.set_maxeval(50)
        self.search.set_ftol_abs(1e-4)

    def evaluate(self, q, target: Targets, *, damped=True):
        points, jac = self.robot.sample(q)
        tips = points[10:]
        distal = tips - points[5:10]
        length = np.linalg.norm(distal, axis=1, keepdims=True) + 1e-8
        unit = distal / length
        pinch = target.pinch
        gradient = np.zeros_like(q)
        tip_jac = jac[10:]

        def accumulate(errors, jacobians, weights, delta, projection=None):
            # Keep a stable summation order across frames. SLSQP is sensitive
            # to rounding when several joints reach their limits together.
            radius = np.linalg.norm(errors, axis=1)
            slopes = weights * np.minimum(radius, delta)
            normals = errors / (radius[:, None] + 1e-8)
            for i in range(len(errors)):
                if slopes[i] == 0:
                    continue
                row = normals[i]
                if projection is not None:
                    row = row @ projection[i]
                gradient[:] += slopes[i] * (row @ jacobians[i])
            return np.where(
                radius <= delta, 0.5 * radius**2, delta * (radius - 0.5 * delta)
            )

        relative = points - self.robot.wrist * 100
        anchors = accumulate(
            relative[10:] - target.anchors, tip_jac, pinch * self.anchor, self.delta
        )
        pair_activation = np.minimum(pinch[START], pinch[END])
        pair_weights = pair_activation * np.where(START == 0, self.contact, self.pair)
        pairs = accumulate(
            (tips[END] - tips[START]) - target.pairs,
            tip_jac[END] - tip_jac[START],
            pair_weights,
            self.delta,
        )

        # Derivative of a unit vector projects onto its tangent plane.
        projection = (np.eye(3) - unit[:, :, None] * unit[:, None, :]) / length[
            :, :, None
        ]
        directions = accumulate(
            unit - target.directions,
            tip_jac - jac[5:10],
            pinch * self.direction,
            self.direction_delta,
            projection,
        )

        # Interleave PIP/DIP/tip by finger so each chain contributes in order.
        posture = (
            accumulate(
                relative[CHAIN_ORDER] - target.posture.reshape(15, 3),
                jac[CHAIN_ORDER],
                np.repeat((1 - pinch) * self.posture / 3, 3),
                self.delta,
            )
            .reshape(5, 3)
            .mean(axis=1)
        )
        cost = (
            self.anchor * np.sum(pinch * anchors)
            + self.contact * np.sum(pinch[1:] * pairs[:4])
            + self.pair * np.sum(pair_activation[4:] * pairs[4:])
            + self.direction * np.sum(pinch * directions)
            + self.posture * np.sum((1 - pinch) * posture)
        )
        if damped and self.previous is not None:
            change = q - self.previous
            cost += self.damping * np.sum(change**2)
            gradient += 2 * self.damping * change
        return float(cost), gradient

    def solve(self, target):
        def objective(q, grad):
            cost, derivative = self.evaluate(q, target)
            if grad.size:
                grad[:] = derivative
            return cost

        seed = self.neutral_qpos if self.previous is None else self.previous
        start = np.clip(seed, *self.robot.joint_limits.T)
        self.search.set_min_objective(objective)
        try:
            solution = self.search.optimize(start)
        except (RuntimeError, nlopt.RoundoffLimited) as exc:
            logging.getLogger(__name__).warning(
                "Holding Dex5-S pose after IK failure: %s", exc
            )
            solution = start
        if not np.isfinite(solution).all():
            raise ValueError("IK returned non-finite joint angles")
        self.previous = solution
        return solution.astype(np.float32)
