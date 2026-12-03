import unittest
import numpy as np

from environment import LaborMarket


class TestEnvironment(unittest.TestCase):

    def setUp(self):
        self.env = LaborMarket(seed=42)

    def test_initial_balances(self):
        np.testing.assert_array_equal(self.env.balances, [5, 5])

    def test_rank_probabilities(self):
        probabilities = self.env.get_rank_probabilities()

        np.testing.assert_allclose(probabilities, [0.8, 0.2])

    def test_probability_sum(self):
        probabilities = self.env.get_win_probabilities([3, 6])

        self.assertAlmostEqual(probabilities.sum(), 1.0)

    def test_cheapest_bid(self):
        np.testing.assert_allclose(self.env.get_win_probabilities([3, 6]), [0.8, 0.2])

    def test_reversed_bids(self):
        np.testing.assert_allclose(self.env.get_win_probabilities([6, 3]), [0.2, 0.8])

    def test_tied_bids(self):
        np.testing.assert_allclose(self.env.get_win_probabilities([4, 4]), [0.5, 0.5])

    def test_state_discretization(self):

        cases = [
            (-1, -1),
            (0, 0),
            (1, 1),
            (8, 8),
            (9, 9),
            (12, 9),
            (13, 10),
            (20, 10),
            (21, 11),
            (30, 11),
            (31, 12),
            (100, 12)
        ]

        for balance, expected in cases:
            self.assertEqual(self.env.get_state(balance), expected)

    def test_step(self):

        states, rewards, terminated, truncated = (self.env.step([1, 4]))

        np.testing.assert_array_equal(self.env.balances, [7, 4])

        np.testing.assert_array_equal(rewards, [3, 0])

        np.testing.assert_array_equal(states, [7, 4])

        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertEqual(self.env.day, 1)

    def test_bankruptcy(self):

        self.env.balances = np.array([5, 0])

        states, rewards, terminated, truncated = (self.env.step([1, 4]))

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(states[1], -1)

    def test_truncation(self):

        self.env.day = 29

        _, _, terminated, truncated = (self.env.step([1, 4]))

        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(self.env.day, 30)

    def test_reset(self):

        self.env.step([1, 4])
        self.env.reset()

        self.assertEqual(self.env.day, 0)

        np.testing.assert_array_equal(self.env.balances, [5, 5])

    def test_empirical_probabilities(self):

        wins = np.zeros(2)
        n_trials = 10000

        for _ in range(n_trials):

            self.env.reset()

            _, rewards, _, _ = self.env.step([1, 4])

            winner = np.argmax(rewards)

            wins[winner] += 1

        observed = wins / n_trials

        np.testing.assert_allclose(observed, [0.8, 0.2], atol=0.02)


if __name__ == "__main__":
    unittest.main()