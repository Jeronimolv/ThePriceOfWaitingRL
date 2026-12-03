import numpy as np
import config

from validation.fixed_opponent import (validate_fixed_opponent)
from storage import (create_run_id, save_csv, save_json)


def main():
    results = []
    summary = []
    seeds = [42, 100, 200, 300, 400]
    run_id = create_run_id("fixed_opponent")

    print("--- FIXED OPPONENT VALIDATION ---")
    print("Run ID:", run_id)

    
    configuration = {    # Save experimental configuration
        "experiment": "Fixed opponent validation",
        "description": (
            "Comparison between learned and "
            "theoretically optimal bidding strategies "
            "against stationary opponents"
        ),
        "seeds": seeds,
        "actions": config.ACTIONS,
        "n_workers": 2,
        "n_states_used": 1,
        "bankruptcy_enabled": False,
        "initial_savings": [config.MAX_DAYS] * 2,
        "allocation_q": config.ALLOCATION_Q,
        "daily_expense": config.DAILY_EXPENSE,
        "alpha": config.ALPHA,
        "gamma": config.GAMMA,
        "epsilon": config.EPSILON,
        "epsilon_min": config.EPSILON_MIN,
        "epsilon_decay": config.EPSILON_DECAY,
        "n_episodes": config.N_EPISODES,
        "max_days": config.MAX_DAYS
    }

    save_json(f"{run_id}/configuration.json", configuration)

    for fixed_bid in config.ACTIONS:    # Run experiments
        for seed in seeds:
            result = validate_fixed_opponent( fixed_bid=fixed_bid, seed=seed)

            results.append(result)

            save_json(f"{run_id}/individual_results.json", results) # Save each completed experiment

            print("-" * 40)

    rows = []

    for result in results:
        row = {
            "fixed_bid": result["fixed_bid"],
            "seed": result["seed"],
            "optimal_bids": str(result["optimal_bids"]),
            "learned_bid": result["learned_bid"],
            "success": result["success"],
            "mae": result["mae"]
        }

        for i, bid in enumerate(config.ACTIONS):
            row[f"learned_q_{bid}"] = (result["learned_q"][i])

            row[f"theoretical_q_{bid}"] = (result["theoretical_q"][i])

        rows.append(row)

    save_csv(f"{run_id}/individual_results.csv", rows)

    print("--- RESULTS BY FIXED BID ---")

    for fixed_bid in config.ACTIONS:
        subset = [r for r in results if r["fixed_bid"] == fixed_bid]
        errors = [r["mae"] for r in subset]

        row = {
            "fixed_bid": fixed_bid,
            "n_experiments": len(subset),
            "success_rate": np.mean([r["success"] for r in subset]),
            "mean_mae": np.mean(errors),
            "std_mae": np.std(errors, ddof=1)
        }

        summary.append(row)

        print(f"Fixed bid: {fixed_bid}")
        print(f"Success rate: {row['success_rate']:.2%}")
        print(f"Mean MAE: {row['mean_mae']:.4f}")
        print(f"MAE std: {row['std_mae']:.4f}")
        print("-" * 40)

    save_csv(f"{run_id}/summary.csv", summary)

    global_summary = {
        "total_experiments": len(results),
        "successful_experiments": sum(int(r["success"]) for r in results),
        "success_rate": np.mean([r["success"] for r in results]),
        "mean_mae": np.mean([r["mae"] for r in results])
    }

    save_json(f"{run_id}/global_summary.json", global_summary)

    print("--- GLOBAL VALIDATION SUMMARY ---")

    print("Total experiments:", global_summary["total_experiments"])
    print(f"Success rate: " f"{global_summary['success_rate']:.2%}")
    print(f"Mean Q-value MAE: " f"{global_summary['mean_mae']:.4f}")
    print("Results saved in:", f"results/{run_id}/")


if __name__ == "__main__":
    main()