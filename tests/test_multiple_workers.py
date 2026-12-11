import unittest
import numpy as np
import config

from environment import LaborMarket
from metrics import Metrics
from worker_metrics import WorkerMetrics


class TestMultipleWorkers(unittest.TestCase):
    def setUp(self):
        self.env = LaborMarket(seed=42, n_workers=5, initial_savings=[5] * 5)

    def test_initial_balances(self):
        np.testing.assert_array_equal(self.env.balances, [5, 5, 5, 5, 5])

    def test_rank_probabilities(self):
        expected = np.array([256, 64, 16, 4, 1]) / 341

        np.testing.assert_allclose(self.env.get_rank_probabilities(), expected)

    def test_distinct_bids(self):
        probabilities = self.env.get_win_probabilities([2, 3, 4, 5, 6])

        np.testing.assert_allclose(probabilities, self.env.get_rank_probabilities())

    def test_equal_bids(self):
        probabilities = self.env.get_win_probabilities([4, 4, 4, 4, 4])

        np.testing.assert_allclose(probabilities, np.full(5, 0.2))

    def test_partial_tie(self):
        probabilities = self.env.get_win_probabilities([2, 2, 4, 5, 6])

        expected = np.array([160, 160, 16, 4, 1]) / 341

        np.testing.assert_allclose(probabilities, expected)

    def test_reversed_bids(self):
        probabilities = self.env.get_win_probabilities([6, 5, 4, 3, 2])

        np.testing.assert_allclose(probabilities, self.env.get_rank_probabilities()[::-1])

    def test_probability_sum(self):
        rng = np.random.default_rng(42)

        for _ in range(1000):
            bids = rng.integers(2, 9, size=5)

            probabilities = (self.env.get_win_probabilities(bids))

            self.assertAlmostEqual(probabilities.sum(), 1.0)

            self.assertTrue(np.all(probabilities >= 0))

    def test_step(self):
        previous_balances = self.env.balances.copy()

        states, rewards, terminated, truncated = (self.env.step([0, 1, 2, 3, 4]))

        self.assertEqual(len(states), 5)
        self.assertEqual(len(rewards), 5)

        self.assertEqual(np.count_nonzero(rewards), 1)

        np.testing.assert_allclose(self.env.balances, previous_balances + rewards - config.DAILY_EXPENSE)

        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_metrics_shape(self):
        metrics = Metrics(n_workers=5)

        self.assertEqual(metrics.visits.shape, (5, config.N_STATES, len(config.ACTIONS)))

    def test_worker_metrics(self):
        metrics = WorkerMetrics(n_workers=5)

        metrics.record_round(
            states=[5, 5, 5, 5, 5],
            actions=[0, 1, 2, 3, 4],
            rewards=[0, 3, 0, 0, 0]
        )

        self.assertEqual(metrics.total_rounds, 1)

        self.assertEqual(metrics.total_wins.sum(), 1)

        np.testing.assert_array_equal(metrics.total_bids, [2, 3, 4, 5, 6])

if __name__ == "__main__":
    unittest.main()