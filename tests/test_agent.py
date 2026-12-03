import unittest
import numpy as np
import config

from agent import Worker


class TestAgent(unittest.TestCase):

    def setUp(self):
        self.worker = Worker(seed=42)

    def test_q_table_shape(self):
        self.assertEqual(self.worker.Q.shape, (config.N_STATES, len(config.ACTIONS)))

    def test_initial_q_values(self):
        self.assertTrue(np.all(self.worker.Q == 0))

    def test_exploration(self):
        self.worker.epsilon = 1.0

        actions = [self.worker.select_action(3) for _ in range(1000)]

        self.assertEqual(set(actions), set(range(len(config.ACTIONS))))

    def test_exploitation(self):
        self.worker.epsilon = 0.0
        self.worker.Q[3, 2] = 10

        for _ in range(100):
            self.assertEqual(self.worker.select_action(3), 2)

    def test_tie_breaking(self):
        self.worker.epsilon = 0.0
        self.worker.Q[3, 1] = 10
        self.worker.Q[3, 4] = 10

        actions = [self.worker.select_action(3) for _ in range(100)]

        self.assertEqual(set(actions), {1, 4})

    def test_q_update(self):

        self.worker.update(
            state=3,
            action=2,
            reward=4,
            next_state=6,
            terminated=False
        )

        self.assertAlmostEqual(self.worker.Q[3, 2], 4 * config.ALPHA)

    def test_future_reward(self):
        self.worker.Q[6, 1] = 20

        self.worker.update(
            state=3,
            action=2,
            reward=4,
            next_state=6,
            terminated=False
        )

        expected = config.ALPHA * (4 + config.GAMMA * 20)

        self.assertAlmostEqual(self.worker.Q[3, 2], expected)

    def test_terminal_update(self):
        self.worker.Q[0, 2] = 10
        self.worker.Q[-1] = 100

        self.worker.update(
            state=0,
            action=2,
            reward=0,
            next_state=-1,
            terminated=True
        )

        self.assertAlmostEqual(self.worker.Q[0, 2], 10 * (1 - config.ALPHA))

    def test_epsilon_decay(self):
        initial = self.worker.epsilon
        self.worker.decay_epsilon()

        expected = max(config.EPSILON_MIN, initial * config.EPSILON_DECAY)

        self.assertAlmostEqual(self.worker.epsilon, expected)

    def test_minimum_epsilon(self):
        for _ in range(10000):
            self.worker.decay_epsilon()

        self.assertAlmostEqual(self.worker.epsilon, config.EPSILON_MIN)

    def test_independent_q_tables(self):
        other_worker = Worker(seed=43)
        self.worker.Q[3, 2] = 10
        self.assertEqual(other_worker.Q[3, 2], 0)


if __name__ == "__main__":
    unittest.main()