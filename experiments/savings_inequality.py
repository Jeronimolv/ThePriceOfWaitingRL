import numpy as np
import config

from train import train
from worker_metrics import WorkerMetrics

from storage import (create_run_id, save_json, save_csv, save_training_results)


SCENARIOS = {
    "equal_savings": [5, 5],
    "unequal_savings": [2, 8],
    "unequal_reversed": [8, 2]
}

def run_experiment(name, initial_savings, seed=42):
    run_id = create_run_id(name)

    individual_metrics = WorkerMetrics(config.N_WORKERS)

    workers, metrics = train(initial_savings=initial_savings, seed=seed, worker_metrics=individual_metrics)

    configuration = {
        "experiment": name,
        "initial_savings": initial_savings,
        "n_workers": config.N_WORKERS,
        "max_days": config.MAX_DAYS,
        "daily_expense": config.DAILY_EXPENSE,
        "actions": config.ACTIONS,
        "allocation_q": config.ALLOCATION_Q,
        "n_states": config.N_STATES,
        "n_episodes": config.N_EPISODES,
        "alpha": config.ALPHA,
        "gamma": config.GAMMA,
        "epsilon": config.EPSILON,
        "epsilon_min": config.EPSILON_MIN,
        "epsilon_decay": config.EPSILON_DECAY,
        "environment_seed": seed,
        "worker_seeds": [seed + 58 + i  for i in range(config.N_WORKERS)]
    }

    save_training_results(run_id, workers, metrics, configuration)

    worker_summary = individual_metrics.get_summary()

    for row in worker_summary:
        row["initial_savings"] = initial_savings[row["worker"]]

    state_summary = (individual_metrics.get_state_summary())

    save_csv(f"{run_id}/worker_summary.csv", worker_summary)
    save_csv(f"{run_id}/state_summary.csv", state_summary)

    market_summary = {
        "scenario": name,
        "seed": seed,
        "initial_savings": initial_savings,
        "total_rounds": individual_metrics.total_rounds,
        "average_bid": (individual_metrics.total_bids.sum() / (individual_metrics.total_rounds * config.N_WORKERS)),
        "average_payment": (individual_metrics.total_rewards.sum() / individual_metrics.total_rounds),
        "average_episode_length": np.mean(metrics.episode_lengths),
        "bankruptcy_rate": np.mean(metrics.bankruptcies)
    }

    save_json(f"{run_id}/market_summary.json", market_summary)

    return {
        "run_id": run_id,
        "market": market_summary,
        "workers": worker_summary
    }

def main():
    comparison_id = create_run_id("savings_inequality")

    results = []
    market_rows = []
    worker_rows = []

    for name, savings in SCENARIOS.items():
        print(f"\n--- {name.upper()} ---")
        print("Initial savings:", savings)

        result = run_experiment(name, savings, seed=42)

        results.append(result)

        market_rows.append({ **result["market"], "run_id": result["run_id"]})

        print("\nMarket results:")

        for key, value in result["market"].items():
            print(f"{key}: {value}")

        print("\nWorker results:")

        for worker in result["workers"]:
            print()

            for key, value in worker.items():
                print(f"{key}: {value}")

            worker_rows.append({
                "scenario": name,
                "seed": 42,
                "run_id": result["run_id"],
                **worker
            })


        save_json(f"{comparison_id}/comparison.json", results)

        save_csv(f"{comparison_id}/market_comparison.csv", market_rows)
        save_csv(f"{comparison_id}/worker_comparison.csv", worker_rows)

    print("\nResults saved in:", f"results/{comparison_id}/")


if __name__ == "__main__":
    main()