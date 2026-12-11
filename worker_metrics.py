import numpy as np
import config


class WorkerMetrics:

    def __init__(self, n_workers):
        self.n_workers = n_workers

        self.total_bids = np.zeros(n_workers)
        self.total_rewards = np.zeros(n_workers)
        self.total_wins = np.zeros(n_workers)
        self.bankruptcies = np.zeros(n_workers)

        self.state_bids = np.zeros((n_workers, config.N_STATES))

        self.state_visits = np.zeros((n_workers, config.N_STATES), dtype=int)

        self.total_rounds = 0
        self.total_episodes = 0

    def record_round(self, states, actions, rewards):
        bids = np.array([config.ACTIONS[a] for a in actions])

        self.total_bids += bids
        self.total_rewards += rewards
        self.total_wins += np.asarray(rewards) > 0
        self.total_rounds += 1

        for i in range(self.n_workers):
            state = states[i]
            self.state_bids[i, state] += bids[i]
            self.state_visits[i, state] += 1

    def record_episode(self, balances):
        self.bankruptcies += np.asarray(balances) < 0
        self.total_episodes += 1

    def get_summary(self):
        results = []

        for i in range(self.n_workers):
            results.append({
                "worker": i,
                "average_bid": (self.total_bids[i] / self.total_rounds),
                "average_reward": (self.total_rewards[i] / self.total_rounds),
                "win_rate": (self.total_wins[i] / self.total_rounds),
                "bankruptcy_rate": (self.bankruptcies[i] / self.total_episodes)
            })

        return results

    def get_state_summary(self):
        results = []

        for i in range(self.n_workers):
            for state in range(config.N_STATES):
                visits = self.state_visits[i, state]

                average_bid = (
                    self.state_bids[i, state] / visits
                    if visits > 0
                    else None
                )

                results.append({
                    "worker": i,
                    "state": state,
                    "visits": visits,
                    "average_bid": average_bid
                })
        return results