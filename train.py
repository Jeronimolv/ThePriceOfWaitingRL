import numpy as np
import config

from environment import LaborMarket
from agent import Worker
from metrics import Metrics

def train():
    env = LaborMarket(seed=42)

    workers = [Worker(seed=100 + i) for i in range(config.N_WORKERS)]

    metrics = Metrics()

    for episode in range(config.N_EPISODES):
        states = env.reset()
        terminated = False
        truncated = False

        episode_bids = []
        episode_rewards = np.zeros(config.N_WORKERS)

        while not (terminated or truncated):

            actions =[ worker.select_action(states[i]) for i, worker in enumerate(workers)]

            next_states, rewards, terminated, truncated = (env.step(actions))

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

    return workers, metrics
        