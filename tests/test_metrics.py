import unittest
import numpy as np
import config

from metrics import Metrics


class TestMetrics(unittest.TestCase):

    def setUp(self):
        self.metrics = Metrics()

    def test_initial_visits(self):
        self.assertTrue(np.all(self.metrics.visits == 0))

    def test_visits_shape(self):
        self.assertEqual(self.metrics.visits.shape,( config.N_WORKERS, config.N_STATES, len(config.ACTIONS)))

    def test_record_visit(self):
        self.metrics.record_visit(0, 3, 2)
        self.metrics.record_visit(0, 3, 2)

        self.assertEqual(self.metrics.visits[0, 3, 2], 2)
        self.assertEqual(self.metrics.visits.sum(), 2)

    def test_independent_worker_visits(self):
        self.metrics.record_visit(0, 3, 2)

        self.assertEqual(self.metrics.visits[1, 3, 2], 0)

    def test_state_visits(self):
        self.metrics.record_visit(0, 3, 2)
        self.metrics.record_visit(0, 3, 4)
        self.metrics.record_visit(0, 5, 1)

        visits = self.metrics.get_state_visits(0)

        self.assertEqual(visits[3], 2)
        self.assertEqual(visits[5], 1)
        self.assertEqual(visits.sum(), 3)

    def test_record_episode(self):

        bids = [3, 5, 4, 6]
        rewards = np.array([3, 6])
        days = 2

        self.metrics.record_episode(bids, rewards, days, terminated=False)
        self.assertAlmostEqual(self.metrics.average_bids[0], 4.5)
        self.assertAlmostEqual(self.metrics.average_payments[0], 4.5)

        np.testing.assert_array_equal(self.metrics.episode_rewards[0], [3, 6])
        self.assertEqual(self.metrics.episode_lengths[0], 2)
        self.assertEqual(self.metrics.bankruptcies[0], 0)

    def test_bankruptcy_record(self):

        self.metrics.record_episode(
            [3, 5],
            np.array([3, 0]),
            days=1,
            terminated=True
        )

        self.assertEqual(self.metrics.bankruptcies[0], 1)

    def test_reward_copy(self):
        rewards = np.array([3, 6])

        self.metrics.record_episode(
            [3, 5, 4, 6],
            rewards,
            days=2,
            terminated=False
        )

        rewards[0] = 100

        self.assertEqual(self.metrics.episode_rewards[0][0], 3)


if __name__ == "__main__":
    unittest.main()