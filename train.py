import numpy as np
import config

from environment import LaborMarket
from agent import Worker
from metrics import Metrics

def train(initial_savings= None, seed=42, worker_metrics=None, n_workers=None):
    env = LaborMarket(seed=seed, initial_savings=initial_savings, n_workers=n_workers)

    n_workers = env.n_workers

    workers = [Worker(seed=seed + 58 + i) for i in range(n_workers)]

    metrics = Metrics(n_workers=n_workers)

    for episode in range(config.N_EPISODES):
        states = env.reset()
        terminated = False
        truncated = False

        episode_bids = []
        episode_rewards = np.zeros(n_workers)

        while not (terminated or truncated):
            actions =[ worker.select_action(states[i]) for i, worker in enumerate(workers)]

            next_states, rewards, terminated, truncated = (env.step(actions))

            if worker_metrics is not None:
                worker_metrics.record_round(states, actions, rewards)


            bids = [config.ACTIONS[a] for a in actions]

            episode_bids.extend(bids)

            episode_rewards += rewards

            for i, worker in enumerate(workers):
                metrics.record_visit(i, states[i], actions[i])

                worker.update(states[i], actions[i], rewards[i], next_states[i], terminated)

            states = next_states

        metrics.record_episode(episode_bids, episode_rewards, env.day, terminated)

        for worker in workers:
            worker.decay_epsilon()

        if(episode + 1)% 1000 == 0:
            print("Episode:", episode + 1)

        if worker_metrics is not None:
            worker_metrics.record_episode(env.balances)

    return workers, metrics
        