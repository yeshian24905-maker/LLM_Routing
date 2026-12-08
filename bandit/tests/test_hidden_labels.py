"""The offline direction policies must decide without ever touching reference answers or correctness labels."""

import unittest

import numpy as np

from bandit.camvo import labeled_calibration
from bandit.direction_trials import run_camvo
from bandit.routing_trials import Dataset, cascade, replay

HAIKU, SONNET, GEMINI, LUNA = range(4)
PRICES = np.array([0.34, 4.68, 3.15, 0.51]) / 1000


class GuardedData:
    """Saved answers only: reading any label attribute fails the test."""

    def __init__(self, votes):
        self.votes = votes
        self.models = ("Haiku", "Sonnet", "Gemini", "Luna")

    def __getattr__(self, name):
        raise AssertionError(f"a policy read data.{name}")


def saved_votes(n=120, seed=3):
    rng = np.random.default_rng(seed)
    votes = rng.choice(list("ABCD"), size=(n, 4)).astype(object)
    votes[::7, HAIKU] = ""  # invalid or blank answers
    votes[::11, LUNA] = ""
    return votes


class HiddenLabelTests(unittest.TestCase):
    def test_cascade_reads_only_saved_answers(self):
        data = GuardedData(saved_votes())
        weights, priority = np.ones(4), (HAIKU, LUNA, GEMINI, SONNET)
        for add_sonnet in (False, True):
            route = cascade((HAIKU, LUNA), GEMINI, GEMINI, SONNET, add_sonnet, weights, priority)
            played = replay(data, np.arange(len(data.votes)), route)
            self.assertEqual(played.queried.shape, data.votes.shape)

    def test_camvo_reads_only_saved_answers(self):
        votes = saved_votes()
        data = GuardedData(votes)
        contexts = np.random.default_rng(5).normal(size=(len(votes), 6))
        indices = np.arange(len(votes))
        labels = np.random.default_rng(7).random((40, 4)) < 0.8  # training-fold labels only
        for prior in (None, labeled_calibration(contexts[:40], labels.astype(float))):
            played, confidence = run_camvo(contexts, PRICES, indices[40:], 0, 0.9, 1, prior, data)
            self.assertEqual(len(played.answers), len(indices) - 40)
            self.assertTrue(np.all(np.isfinite(confidence)))

    def test_decisions_do_not_depend_on_labels(self):
        """Two full datasets whose correctness labels disagree everywhere give identical decisions."""
        votes = saved_votes()
        n = len(votes)
        contexts = np.random.default_rng(9).normal(size=(n, 6))
        labels = np.random.default_rng(11).random(votes.shape) < 0.8
        route = cascade((HAIKU, LUNA), GEMINI, GEMINI, SONNET, True, np.ones(4), (HAIKU, LUNA, GEMINI, SONNET))
        runs = []
        for correct in (labels, ~labels):
            data = Dataset(tuple(map(str, range(n))), np.array(["s"] * n), np.array(["multiple-choice"] * n),
                           ("",) * n, np.zeros((n, 1)), ("Haiku", "Sonnet", "Gemini", "Luna"), votes, correct,
                           np.zeros(votes.shape), "hash", 0)
            runs.append(replay(data, np.arange(n), route))
            runs.append(run_camvo(contexts, PRICES, np.arange(n), 4, 0.88, 1, None, data)[0])
        for first, second in ((runs[0], runs[2]), (runs[1], runs[3])):
            np.testing.assert_array_equal(first.answers, second.answers)
            np.testing.assert_array_equal(first.queried, second.queried)

    def test_invalid_answer_escalates(self):
        votes = np.array([["", "B", "A", ""], ["A", "B", "C", "A"]], dtype=object)
        route = cascade((HAIKU, LUNA), GEMINI, GEMINI, SONNET, False, np.ones(4), (HAIKU, LUNA, GEMINI, SONNET))
        played = replay(GuardedData(votes), np.arange(2), route)
        self.assertEqual(list(played.answers), ["A", "A"])
        self.assertTrue(played.queried[0, GEMINI])
        self.assertFalse(played.queried[1, GEMINI])

    def test_policy_cannot_return_an_unqueried_answer(self):
        votes = np.array([["A", "B", "C", "D"]], dtype=object)
        with self.assertRaises(ValueError):
            replay(GuardedData(votes), np.arange(1), lambda _i, ask: (ask(HAIKU), "C")[1])


if __name__ == "__main__":
    unittest.main()
