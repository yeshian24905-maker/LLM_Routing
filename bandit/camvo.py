"""Online cost-aware majority voting from Elumar, Tekin and Yagan (2025)."""

from itertools import combinations
import math

import numpy as np
from scipy.special import betaincc, betaln, expit


def plurality(votes, weights, priority):
    """Aggregate valid votes with a fixed, label-independent tie-break order."""
    scores = {}
    for arm, vote in votes.items():
        if vote:
            scores[vote] = scores.get(vote, 0.0) + weights[arm]
    if not scores:
        return ""
    return max(
        (votes[arm] for arm in priority if arm in votes and votes[arm]),
        key=scores.__getitem__,
    )


class CaMVo:
    """Algorithm 1 with the Beta-CDF approximation from Appendix D."""

    def __init__(self, costs, dimension, delta, minimum, calibration=None):
        self.delta = delta
        self.arms = tuple(range(len(costs)))
        self.subsets = sorted(
            (subset for size in range(minimum, len(costs) + 1)
             for subset in combinations(self.arms, size)),
            key=lambda subset: (sum(costs[i] for i in subset), len(subset), subset),
        )
        self.membership = np.array([
            [float(arm in subset) for arm in self.arms] for subset in self.subsets
        ])
        self.priority = tuple(sorted(self.arms, key=lambda arm: (costs[arm], arm)))
        self.full = self.subsets.index(self.arms)
        self.last_confidence = float("nan")
        self.inverse = np.tile(np.eye(dimension), (len(costs), 1, 1))
        self.b = np.zeros((len(costs), dimension))
        self.count = np.zeros((len(costs), 2))
        self.total = np.zeros_like(self.count)
        self.square = np.zeros_like(self.count)
        self.shape_a = np.ones_like(self.count)
        self.shape_b = np.ones_like(self.count)
        self.beta_normalizer = np.zeros_like(self.count)
        if calibration is not None:
            self.inverse, self.b, self.count, self.total, self.square = (
                array.copy() for array in calibration
            )
            self._fit_beta(np.arange(len(costs)))
        self.step = 0

    def _fit_beta(self, arms):
        counts = self.count[arms]
        denominator = np.maximum(counts, 1)
        mean = np.clip(self.total[arms] / denominator, 1e-6, 1 - 1e-6)
        variance = np.maximum(self.square[arms] / denominator - mean**2, 1e-6)
        concentration = mean * (1 - mean) / variance - 1
        usable = (counts >= 2) & (concentration > 0)
        self.shape_a[arms] = np.where(usable, mean * concentration, 1)
        self.shape_b[arms] = np.where(usable, (1 - mean) * concentration, 1)
        self.beta_normalizer[arms] = betaln(self.shape_a[arms], self.shape_b[arms])

    def decide(self, context):
        self.step += 1
        projected = self.inverse @ context
        q = np.clip(np.einsum("ij,ij->i", projected, self.b), 0, 1)
        theta = np.clip(q - 0.25 * np.sqrt(np.maximum(projected @ context, 0)), 1e-6, 1 - 1e-6)
        observations = self.count.sum(axis=1)
        mu = np.divide(
            self.count[:, 1], observations, out=np.full(len(self.arms), 0.5), where=observations > 0,
        )
        prior = np.clip(mu, 1e-6, 1 - 1e-6)
        likelihood = (
            (self.shape_a - 1) * np.log(theta[:, None])
            + (self.shape_b - 1) * np.log1p(-theta[:, None])
            - self.beta_normalizer
        )
        estimate = expit(np.log(prior) - np.log1p(-prior) + likelihood[:, 1] - likelihood[:, 0])
        smoothing = math.log1p(self.step)
        lower = (estimate * observations + smoothing / 2) / (observations + smoothing)
        weights = mu * q
        total_weight = self.membership @ weights
        correct_weight = self.membership @ (weights * lower)
        confidence = betaincc(
            np.maximum(correct_weight, 1e-12),
            np.maximum(total_weight - correct_weight, 1e-12),
            0.5,
        )
        # Eq. (4) uses the subset confidence directly. An entirely uninitialized
        # vote has no positive weight and triggers the full-set fallback.
        eligible = np.flatnonzero((total_weight > 0) & (confidence >= self.delta))
        index = int(eligible[0]) if len(eligible) else self.full
        # Recorded for reliability diagnostics only; it does not change the decision.
        self.last_confidence = float(confidence[index])
        return self.subsets[index], weights, q

    def update(self, context, votes, selected, q):
        if len(votes) <= 1 or not selected:
            return
        arms = np.fromiter(votes, dtype=int)
        agreements = np.array([int(votes[arm] == selected) for arm in arms])
        projected = self.inverse[arms] @ context
        self.inverse[arms] -= (
            projected[:, :, None] * projected[:, None, :]
            / (1 + projected @ context)[:, None, None]
        )
        self.b[arms] += agreements[:, None] * context
        self.count[arms, agreements] += 1
        self.total[arms, agreements] += q[arms]
        self.square[arms, agreements] += q[arms] ** 2
        self._fit_beta(arms)


def labeled_calibration(contexts, labels):
    """Optional training-only warm start for the LinUCB and Beta statistics."""
    inverse = np.linalg.inv(np.eye(contexts.shape[1]) + contexts.T @ contexts)
    b = labels.T @ contexts
    predictions = np.clip(contexts @ inverse @ b.T, 0, 1)
    count = np.stack(((1 - labels).sum(axis=0), labels.sum(axis=0)), axis=1)
    total = np.stack((((1 - labels) * predictions).sum(axis=0),
                      (labels * predictions).sum(axis=0)), axis=1)
    square = np.stack((((1 - labels) * predictions**2).sum(axis=0),
                       (labels * predictions**2).sum(axis=0)), axis=1)
    return np.tile(inverse, (labels.shape[1], 1, 1)), b, count, total, square
