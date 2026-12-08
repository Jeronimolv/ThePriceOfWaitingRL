import numpy as np
import config

from environment import LaborMarket
from agent import Worker
from metrics import Metrics
from evaluation import plot_training

from storage import (create_run_id, save_training_results, save_csv, save_json)


def train_static_market(seed=42):
    env = LaborMarket(seed=seed)

    workers = [ Worker(seed=seed + 58 + i)  for i in range(2)]

    metrics = Metrics()
    round_history = []
    state = 0

    for episode in range(config.N_EPISODES):
        env.reset()

        env.balances = np.full( 2, config.MAX_DAYS * config.DAILY_EXPENSE)        # Prevent insolvency

        episode_bids = []
        episode_rewards = np.zeros(2)

        for day in range(config.MAX_DAYS):
            actions = [ worker.select_action(state)  for worker in workers ]

            bids = [ config.ACTIONS[a] for a in actions ]

            _, rewards, terminated, _ = env.step(actions)

            assert not terminated

            episode_bids.extend(bids)
            episode_rewards += rewards

            round_history.append({
                "episode": episode + 1,
                "day": day + 1,
                "bid_0": bids[0],
                "bid_1": bids[1],
                "reward_0": rewards[0],
                "reward_1": rewards[1],
                "epsilon_0": workers[0].epsilon,
                "epsilon_1": workers[1].epsilon
            })

            for i, worker in enumerate(workers):
                metrics.record_visit(i, state, actions[i])

                worker.update(state, actions[i], rewards[i], state, terminated=False)

        for worker in workers:
            worker.decay_epsilon()

        metrics.record_episode(episode_bids, episode_rewards, config.MAX_DAYS, terminated=False)

        if (episode + 1) % 1000 == 0:
            print("Episode:", episode + 1)

    return workers, metrics, round_history


def analyze_static_market(workers, metrics, round_history):
    last_episodes = 1000
    cutoff = config.N_EPISODES - last_episodes

    recent_rounds = [ row for row in round_history  if row["episode"] > cutoff ]

    summary = {
        "average_bid": np.mean(metrics.average_bids),
        "average_payment": np.mean(metrics.average_payments),
        "last_1000_average_bid": np.mean(metrics.average_bids[-last_episodes:]),
        "last_1000_average_payment": np.mean(metrics.average_payments[-last_episodes:]),
        "workers": []
    }

    for i, worker in enumerate(workers):
        visits = metrics.visits[i, 0]
        historical_distribution = (visits / visits.sum())

        recent_bids = np.array([ row[f"bid_{i}"]  for row in recent_rounds ])

        recent_distribution = np.array([ np.mean(recent_bids == bid)  for bid in config.ACTIONS ])

        worker_summary = {
            "worker": i,
            "actions": config.ACTIONS,
            "q_values": worker.Q[0].copy(),
            "greedy_bids": [
                config.ACTIONS[a]
                for a in np.flatnonzero(worker.Q[0] == worker.Q[0].max())
            ],
            "historical_distribution": historical_distribution,
            "recent_distribution": recent_distribution
        }

        summary["workers"].append(worker_summary)

        print(f"\n--- WORKER {i} ---")

        print("Q-values:")
        print(np.round(worker.Q[0], 4))

        print("Final greedy bids:", worker_summary["greedy_bids"])

        print("Historical distribution:")
        print(np.round(historical_distribution, 4))

        print("Last 1000 episodes distribution:")
        print(np.round(recent_distribution, 4))

    print("\n--- MARKET RESULTS ---")

    for key, value in summary.items():
        if key != "workers":
            print(f"{key}: {value}")

    return summary

def main():
    seed = 42
    run_id = create_run_id("static_multi_agent_market")
    
    configuration = {
        "experiment": "Static multi-agent market",
        "description": (
            "Two independent Q-learning workers "
            "competing without financial constraints"
        ),
        "n_workers": 2,
        "n_states_used": 1,
        "actions": config.ACTIONS,
        "allocation_q": config.ALLOCATION_Q,
        "daily_expense": config.DAILY_EXPENSE,
        "initial_savings": [config.MAX_DAYS * config.DAILY_EXPENSE] * 2,
        "alpha": config.ALPHA,
        "gamma": config.GAMMA,
        "epsilon": config.EPSILON,
        "epsilon_min": config.EPSILON_MIN,
        "epsilon_decay": config.EPSILON_DECAY,
        "n_episodes": config.N_EPISODES,
        "max_days": config.MAX_DAYS,
        "environment_seed": seed,
        "worker_seeds": [seed + 58, seed + 59],
        "financial_constraints": False,
        "bankruptcy_possible": False,
        "observation": "Constant state",
        "reward": "Payment received",
        "recent_analysis_window": 1000,
        "plot_moving_average_window": 100
    }

    workers, metrics, round_history = train_static_market(seed=seed)

    save_training_results(run_id, workers, metrics, configuration)
    save_csv(f"{run_id}/round_history.csv", round_history)

    summary = analyze_static_market( workers, metrics, round_history)

    save_json(f"{run_id}/strategy_analysis.json", summary)

    plot_training(metrics, window=100, run_id=run_id)

if __name__ == "__main__":
    main()