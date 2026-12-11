import config

from experiments.savings_inequality import (run_experiment as run_savings_experiment)

from experiments.market_competition import (run_experiment as run_competition_experiment)

from storage import (create_run_id, save_csv, save_json)


TEST_MODE = False

SEEDS = [
    42, 100, 200, 300, 400,
    500, 600, 700, 800, 900
]

SCENARIOS = [
    {
        "name": "equal_savings",
        "type": "savings",
        "savings": [5, 5]
    },
    {
        "name": "unequal_savings",
        "type": "savings",
        "savings": [2, 8]
    },
    {
        "name": "unequal_reversed",
        "type": "savings",
        "savings": [8, 2]
    },
    {
        "name": "five_workers_savings_5",
        "type": "competition",
        "n_workers": 5,
        "savings": 5
    },
    {
        "name": "five_workers_savings_10",
        "type": "competition",
        "n_workers": 5,
        "savings": 10
    },
    {
        "name": "two_workers_savings_20",
        "type": "competition",
        "n_workers": 2,
        "savings": 20
    },
    {
        "name": "five_workers_savings_20",
        "type": "competition",
        "n_workers": 5,
        "savings": 20
    },
    {
        "name": "two_workers_savings_30",
        "type": "competition",
        "n_workers": 2,
        "savings": 30
    },
    {
        "name": "five_workers_savings_30",
        "type": "competition",
        "n_workers": 5,
        "savings": 30
    }
]


if TEST_MODE:
    SEEDS = SEEDS[:2]
    SCENARIOS = SCENARIOS[:2]



def run_scenario(scenario, seed):
    name = scenario["name"]

    experiment_name = (f"robustness_{name}_seed_{seed}")

    if scenario["type"] == "savings":
        result = run_savings_experiment(experiment_name, scenario["savings"], seed=seed)

    elif scenario["type"] == "competition":
        result = run_competition_experiment(experiment_name, scenario["n_workers"], scenario["savings"], seed=seed)

    else:
        raise ValueError(f"Unknown scenario type: {scenario['type']}")

    return result


def normalize_market_result(scenario, seed, result):
    market = result["market"]
    initial_savings = market["initial_savings"]
    n_workers = len(initial_savings)
    average_payment = market["average_payment"]

    individual_bankruptcy_rate = (
        sum(
            worker["bankruptcy_rate"]
            for worker in result["workers"]
        ) / n_workers
    )

    return {
        "scenario": scenario["name"],
        "seed": seed,
        "run_id": result["run_id"],
        "n_workers": n_workers,
        "initial_savings": initial_savings,
        "total_rounds": market["total_rounds"],
        "average_bid": market["average_bid"],
        "average_payment": average_payment,
        "average_reward_per_worker": (average_payment / n_workers),
        "average_episode_length": (market["average_episode_length"]),
        "bankruptcy_rate": market["bankruptcy_rate"],
        "average_individual_bankruptcy_rate": (individual_bankruptcy_rate),
        "average_daily_savings_change": (average_payment - n_workers * config.DAILY_EXPENSE)
    }


def normalize_worker_results(scenario, seed, result):
    rows = []
    initial_savings = (result["market"]["initial_savings"])

    for worker in result["workers"]:
        worker_id = worker["worker"]

        rows.append({
            "scenario": scenario["name"],
            "seed": seed,
            "run_id": result["run_id"],
            "n_workers": len(initial_savings),
            "worker": worker_id,
            "initial_savings": (initial_savings[worker_id]),
            "average_bid": worker["average_bid"],
            "average_reward": worker["average_reward"],
            "win_rate": worker["win_rate"],
            "bankruptcy_rate": worker["bankruptcy_rate"]
        })

    return rows


def main():
    experiment_name = ("financial_robustness_test"  if TEST_MODE  else "financial_robustness")

    comparison_id = create_run_id(experiment_name)
    market_rows = []
    worker_rows = []
    total_runs = len(SEEDS) * len(SCENARIOS)
    completed_runs = 0

    save_json(f"{comparison_id}/configuration.json", {
            "experiment": "Financial robustness analysis",
            "test_mode": TEST_MODE,
            "seeds": SEEDS,
            "scenarios": SCENARIOS,
            "total_runs": total_runs,
            "episodes_per_run": config.N_EPISODES
        }
    )

    print("Financial robustness analysis")
    print("Test mode:", TEST_MODE)
    print("Seeds:", SEEDS)
    print("Scenarios:", len(SCENARIOS))
    print("Total runs:", total_runs)

    for scenario in SCENARIOS:
        for seed in SEEDS:
            print("\n" + "=" * 60)
            print(f"Run {completed_runs + 1}/{total_runs}")
            print("Scenario:", scenario["name"])
            print("Seed:", seed)

            result = run_scenario(scenario, seed)
            market_row = normalize_market_result( scenario, seed, result)
            worker_result = normalize_worker_results(scenario, seed, result)
            market_rows.append(market_row)
            worker_rows.extend(worker_result)
            completed_runs += 1

            print("\nMarket summary:")

            for key, value in market_row.items():
                print(f"{key}: {value}")

            save_csv(f"{comparison_id}/market_results.csv", market_rows)
            save_csv(f"{comparison_id}/worker_results.csv", worker_rows)

            save_json(f"{comparison_id}/progress.json",
                {
                    "completed_runs": completed_runs,
                    "total_runs": total_runs
                }
            )

            print(f"\nCompleted: " f"{completed_runs}/{total_runs}")

    print("\nAll robustness experiments completed.")
    print("Results saved in:", f"results/{comparison_id}/")


if __name__ == "__main__":
    main()