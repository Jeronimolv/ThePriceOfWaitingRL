import numpy as np
import config

from train import train
from worker_metrics import WorkerMetrics

from storage import (create_run_id, save_json, save_csv, save_training_results)

SCENARIOS = {
    "two_workers_savings_30": (2, 30),
    "five_workers_savings_30": (5, 30)
}

def run_experiment(name, n_workers, savings, seed=42):
    run_id = create_run_id(name)

    initial_savings = [savings] * n_workers
    individual_metrics = WorkerMetrics(n_workers)

    workers, metrics = train(initial_savings=initial_savings, seed=seed, worker_metrics=individual_metrics, n_workers=n_workers)

    assert individual_metrics.total_rounds == sum(metrics.episode_lengths)

    assert individual_metrics.total_wins.sum() == (individual_metrics.total_rounds)

    assert np.all(individual_metrics.state_visits.sum(axis=1) == individual_metrics.total_rounds)

    configuration = {
        "experiment": name,
        "n_workers": n_workers,
        "initial_savings": initial_savings,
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
        "worker_seeds": [seed + 58 + i  for i in range(n_workers)]
    }

    save_training_results(run_id, workers, metrics, configuration)

    worker_summary = individual_metrics.get_summary()
    state_summary = individual_metrics.get_state_summary()

    save_csv(f"{run_id}/worker_summary.csv", worker_summary)
    save_csv(f"{run_id}/state_summary.csv", state_summary)

    total_rounds = individual_metrics.total_rounds

    average_payment = (individual_metrics.total_rewards.sum() / total_rounds)

    market_summary = {
        "scenario": name,
        "seed": seed,
        "n_workers": n_workers,
        "initial_savings": initial_savings,
        "total_rounds": total_rounds,
        "average_bid": (individual_metrics.total_bids.sum() / (total_rounds * n_workers)),
        "average_payment": average_payment,
        "average_reward_per_worker": (average_payment / n_workers),
        "average_episode_length": np.mean(metrics.episode_lengths),
        "bankruptcy_rate": np.mean(metrics.bankruptcies),
        "average_individual_bankruptcy_rate": np.mean(individual_metrics.bankruptcies / config.N_EPISODES),
        "average_daily_savings_change": (average_payment - n_workers * config.DAILY_EXPENSE)
    }

    save_json(f"{run_id}/market_summary.json", market_summary)

    return {
        "run_id": run_id,
        "market": market_summary,
        "workers": worker_summary
    }


def main():
    comparison_id = create_run_id("market_competition")

    results = []
    market_rows = []
    worker_rows = []

    for name, (n_workers, savings) in SCENARIOS.items():
        print(f"\n--- {name.upper()} ---")
        print("Workers:", n_workers)
        print("Initial savings per worker:", savings)

        result = run_experiment(name, n_workers, savings, seed=42)
        results.append(result)

        market_rows.append({**result["market"], "run_id": result["run_id"]})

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
                "n_workers": n_workers,
                "seed": 42,
                "run_id": result["run_id"], **worker
            })

        save_json(f"{comparison_id}/comparison.json", results)

        save_csv(f"{comparison_id}/market_comparison.csv", market_rows)
        save_csv(f"{comparison_id}/worker_comparison.csv", worker_rows)

    print("\nResults saved in:", f"results/{comparison_id}/")

if __name__ == "__main__":
    main()