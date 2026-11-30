import numpy as np
import config

class Worker:

    def __init__(self, seed=None):
        self.n_states = config.N_STATES
        self.n_actions = len(config.ACTIONS)

        self.alpha = config.ALPHA
        self.gamma = config.GAMMA

        self.epsilon = config.EPSILON
        self.epsilon_min = config.EPSILON_MIN
        self.epsilon_decay = config.EPSILON_DECAY

        self.rng = np.random.default_rng(seed)

        self.Q = np.zeros((self.n_states, self.n_actions))

    def select_action(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        else:
            q_values = self.Q[state]

            best_actions = np.where(q_values == q_values.max())[0]

        return self.rng.choice(best_actions)

    def update(self, state, action, reward, next_state, terminated):
        current_q = self.Q[state, action]

        if terminated:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])

        td_error = target - current_q
        self.Q[state, action] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon =max(self.epsilon_min, self.epsilon * self.epsilon_decay)