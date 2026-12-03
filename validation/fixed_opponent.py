import numpy as np
import config

from environment import LaborMarket
from agent import Worker

def validate_fixed_opponent(fixed_bid=5, seed=42):
    env=LaborMarket(seed=seed)
    worker = Worker(seed=seed+1)
    fixed_action = config.ACTIONS.index(fixed_bid)
    state=0

    for episode in range(config.N_EPISODES):
        env.reset()
        env.balances = np.full(2, config.MAX_DAYS)

        for day in range(config.MAX_DAYS):
            action = worker.select_action(state)
            actions = [action, fixed_action]

            _, rewards, _, _ = env.step(actions)

            worker.update(
                state,
                action,
                rewards[0],
                state,
                terminated=False
            )

        worker.decay_epsilon()

    expected_rewards = np.array([
        bid *
        (0.8 if bid <fixed_bid 
         else 0.5 if bid == fixed_bid 
         else 0.2)
        for bid in config.ACTIONS])

    optimal_value = (expected_rewards.max() / (1-worker.gamma))

    theoretical_q = (expected_rewards + worker.gamma * optimal_value)

    learned_q = worker.Q[state].copy()

    best_action = np.argmax(learned_q)

    optimal_actions = np.flatnonzero(np.isclose(theoretical_q, theoretical_q.max()))

    optimal_bids = [config.ACTIONS[a] for a in optimal_actions]

    learned_bid = config.ACTIONS[best_action]

    success = best_action in optimal_actions


    print("Fixed opponent bid:", fixed_bid)

    print("Theoretical Q-values:")
    print(np.round(theoretical_q, 2))

    print("Learned Q-values:")
    print(np.round(learned_q, 2))
    print("Theoretical optimal bids:", optimal_bids)
    print("Learned optimal bid:", learned_bid)
    print("Optimal action found:", success)

    print("Q-value MAE:", np.mean(np.abs(theoretical_q - learned_q)))

    return {
        "fixed_bid": fixed_bid,
        "seed": seed,
        "learned_q": learned_q,
        "theoretical_q": theoretical_q,
        "optimal_bids": optimal_bids,
        "learned_bid": learned_bid,
        "success": success,
        "mae": np.mean(
            np.abs(theoretical_q - learned_q)
        )
    }