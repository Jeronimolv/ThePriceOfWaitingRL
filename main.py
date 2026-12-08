from train import train
from evaluation import plot_training
import numpy as np
import config

from storage import (create_run_id, save_training_results)

workers, metrics = train()

# Individual worker results
for i, worker in enumerate(workers):

    print("\nWorker:", i)

    print("Q-table:")
    print(np.round(worker.Q, 2))

    print("State-action visits:")
    print(metrics.visits[i])

    print("Total visits per state:")
    print(metrics.get_state_visits(i))


# Market results
print("\n--- MARKET RESULTS ---")

print("Average bid:",
      np.mean(metrics.average_bids))

print("Average winning payment:",
      np.mean(metrics.average_payments))

print("Average episode length:",
      np.mean(metrics.episode_lengths))

print("Bankruptcy rate:",
      np.mean(metrics.bankruptcies) * 100, "%")


# Consistency check
print("\n--- VALIDATION ---")

total_days = sum(metrics.episode_lengths)

print("Total simulated days:", total_days)

for i in range(config.N_WORKERS):

    total_visits = metrics.visits[i].sum()

    print("Worker", i, "visits:", total_visits)

    assert total_visits == total_days


# Generate plots
run_id = create_run_id("baseline_financial_market")

configuration = {
    "experiment": "Baseline financial market",
    "description": (
        "Independent tabular Q-learning with "
        "equal initial savings and financial constraints"
    ),
    "n_workers": config.N_WORKERS,
    "n_states": config.N_STATES,
    "actions": config.ACTIONS,
    "initial_savings": config.INITIAL_SAVINGS,
    "daily_expense": config.DAILY_EXPENSE,
    "allocation_q": config.ALLOCATION_Q,
    "alpha": config.ALPHA,
    "gamma": config.GAMMA,
    "epsilon": config.EPSILON,
    "epsilon_min": config.EPSILON_MIN,
    "epsilon_decay": config.EPSILON_DECAY,
    "n_episodes": config.N_EPISODES,
    "max_days": config.MAX_DAYS,
    "environment_seed": 42,
    "worker_seeds": [100 + i for i in range(config.N_WORKERS)],
    "bankruptcy_enabled": True,
    "termination_condition": "First worker insolvency",
    "reward": "Payment received",
    "observation": "Discretized individual savings",
    "plot_moving_average_window": 100
}

save_training_results(run_id, workers, metrics, configuration)

plot_training(metrics,window=100, run_id=run_id)