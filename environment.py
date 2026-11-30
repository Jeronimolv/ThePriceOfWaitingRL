import numpy as np
import config

class LaborMarket:

    def __init__(self, seed=None):
        self.n_workers = config.N_WORKERS
        self.max_days = config.MAX_DAYS
        self.expense = config.DAILY_EXPENSE
        self.actions = config.ACTIONS
        self.q = config.ALLOCATION_Q

        self.initial_savings = np.array(config.INITIAL_SAVINGS)

        self.rng = np.random.default_rng(seed)

        self.reset()

    def reset(self):
        self.day = 0
        self.balances = self.initial_savings.copy()

        return self.get_states()

    def get_state(self, balance):

        if balance < 0:
            return -1 #"dead"

        if balance <=8:
            return int(balance)

        if balance <= 12:
            return 9

        if balance <= 20:
            return 10

        if balance <= 30:
            return 11

        return 12

    def get_states(self):
        return np.array([self.get_state(b) for b in self.balances])

    def get_rank_probabilities(self):

        weights = self.q ** np.arange(self.n_workers)

        probabilities = weights / weights.sum()

        return probabilities

    def get_win_probabilities(self, bids):

        bids = np.array(bids)

        rank_probs = self.get_rank_probabilities()

        probabilities = np.zeros(self.n_workers)

        position = 0

        for bid in np.unique(bids):

            workers = np.where(bids == bid)[0]

            n_tied = len(workers)

            probability = rank_probs[position:position + n_tied].mean()

            probabilities[workers] = probability

            position =+ n_tied
        
        return probabilities

    def step(self, actions):
        bids = np.array([self.actions[a] for a in actions])

        probabilities = self.get_win_probabilities(bids)

        winner = self.rng.choice(self.n_workers, p=probabilities)

        rewards = np.zeros(self.n_workers)
        rewards[winner]=bids[winner]

        self.balances = self.balances + rewards - self.expense

        self.day += 1

        terminated = bool(np.any(self.balances < 0))
        truncated = self.day >=self.max_days

        return self.get_states(), rewards, terminated, truncated