import numpy as np
import config


class Metrics:
    def __init__(self, n_workers=None):
        self.n_workers = (config.N_WORKERS if n_workers is None else n_workers)
        self.visits = np.zeros( (self.n_workers, config.N_STATES, len(config.ACTIONS)), dtype=int)
        self.average_bids = []
        self.average_payments = []
        self.episode_rewards = []
        self.episode_lengths = []
        self.bankruptcies = []

    def record_visit(self, worker_id, state, action):
        self.visits[worker_id, state, action] += 1

    def get_state_visits(self, worker_id):
        return self.visits[worker_id].sum(axis=1)

    def record_episode(self, bids, rewards, days, terminated):
        self.average_bids.append(np.mean(bids))
        self.average_payments.append(np.sum(rewards)/days)
        self.episode_rewards.append(rewards.copy())
        self.episode_lengths.append(days)
        self.bankruptcies.append(int(terminated))