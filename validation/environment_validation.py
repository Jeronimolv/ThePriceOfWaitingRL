import numpy as np
import config

from environment import LaborMarket
from validation.game_theory import build_payoff_matrices

from storage import (create_run_id, save_csv, save_json, save_matrix)

def validate_environment(n_trials=10000, seed=42):
    env = LaborMarket(seed=seed)
    theoretical_0, theoretical_1 = build_payoff_matrices()
    n_actions = len(config.ACTIONS)

    empirical_0 = np.zeros((n_actions, n_actions))
    empirical_1 = np.zeros((n_actions, n_actions))

    results = []

    for i, bid_0 in enumerate(config.ACTIONS):
        for j, bid_1 in enumerate(config.ACTIONS):
            total_rewards = np.zeros(2)

            for _ in range(n_trials):
                env.reset()
                _, rewards, _, _ = env.step([i, j])
                total_rewards += rewards

            average_rewards = total_rewards / n_trials

            empirical_0[i, j] = average_rewards[0]
            empirical_1[i, j] = average_rewards[1]

            results.append({
                "bid_0": bid_0,
                "bid_1": bid_1,
                "theoretical_reward_0": theoretical_0[i, j],
                "empirical_reward_0": empirical_0[i, j],
                "theoretical_reward_1": theoretical_1[i, j],
                "empirical_reward_1": empirical_1[i, j],
                "absolute_error_0": abs(theoretical_0[i, j] - empirical_0[i, j]),
                "absolute_error_1": abs(theoretical_1[i, j] - empirical_1[i, j])
            })

    errors_0 = np.abs(theoretical_0 - empirical_0)
    errors_1 = np.abs(theoretical_1 - empirical_1)

    all_errors = np.concatenate([errors_0.flatten(), errors_1.flatten()])

    summary = {
        "n_combinations": n_actions ** 2,
        "trials_per_combination": n_trials,
        "total_trials": n_actions ** 2 * n_trials,
        "mean_absolute_error": np.mean(all_errors),
        "maximum_absolute_error": np.max(all_errors),
        "rmse": np.sqrt(np.mean(all_errors ** 2))
    }

    run_id = create_run_id("environment_validation")

    save_json(
        f"{run_id}/configuration.json",
        {
            "experiment": "Environment payoff validation",
            "description": (
                "Comparison between theoretical and empirical "
                "expected rewards for all bid combinations"
            ),
            "actions": config.ACTIONS,
            "n_workers": 2,
            "allocation_q": config.ALLOCATION_Q,
            "n_trials": n_trials,
            "seed": seed,
            "learning_enabled": False,
            "reset_between_trials": True
        }
    )

    save_csv(f"{run_id}/individual_results.csv",results)
    save_matrix(f"{run_id}/empirical_payoff_0.csv", empirical_0)
    save_matrix(f"{run_id}/empirical_payoff_1.csv", empirical_1)
    save_matrix(f"{run_id}/theoretical_payoff_0.csv", theoretical_0)
    save_matrix(f"{run_id}/theoretical_payoff_1.csv", theoretical_1)

    save_json(f"{run_id}/summary.json", summary)

    print("--- ENVIRONMENT VALIDATION ---")

    print("Theoretical payoff matrix (Worker 0):")
    print(np.round(theoretical_0, 4))

    print("Empirical payoff matrix (Worker 0):")
    print(np.round(empirical_0, 4))

    print("\n--- SUMMARY ---")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Results saved in:", f"results/{run_id}/")

    return summary


if __name__ == "__main__":
    validate_environment()