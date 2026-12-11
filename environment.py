import numpy as np
import config

class LaborMarket:

    def __init__(self, seed=None, initial_savings=None, n_workers=None):
        self.n_workers = (config.N_WORKERS if n_workers is None else n_workers)
        self.max_days = config.MAX_DAYS
        self.expense = config.DAILY_EXPENSE
        self.actions = config.ACTIONS
        self.q = config.ALLOCATION_Q

        #self.initial_savings = np.array(config.INITIAL_SAVINGS if initial_savings is None else initial_savings, dtype=float)

        if initial_savings is None:
            if self.n_workers == config.N_WORKERS:
                initial_savings = config.INITIAL_SAVINGS
            else:
                initial_savings = [5] * self.n_workers

        self.initial_savings = np.array(initial_savings, dtype=float)

        assert len(self.initial_savings) == self.n_workers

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
        bids = np.asarray(bids)

        rank_probabilities = self.get_rank_probabilities()
        probabilities = np.zeros(self.n_workers)
        sorted_bids = np.unique(bids)
        rank = 0

        for bid in sorted_bids:
            tied_workers = np.flatnonzero(bids == bid)

            n_tied = len(tied_workers)

            probability = np.mean(rank_probabilities[rank:rank + n_tied])

            probabilities[tied_workers] = probability

            rank += n_tied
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