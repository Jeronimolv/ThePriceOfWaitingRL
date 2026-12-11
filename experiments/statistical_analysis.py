import csv
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

RESULTS_DIR = Path("results")


MARKET_METRICS = [
    "average_bid",
    "average_payment",
    "average_reward_per_worker",
    "average_episode_length",
    "bankruptcy_rate",
    "average_individual_bankruptcy_rate",
    "average_daily_savings_change"
]

WORKER_METRICS = [
    "average_bid",
    "average_reward",
    "win_rate",
    "bankruptcy_rate"
]


def load_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))

        writer.writeheader()
        writer.writerows(rows)


def calculate_statistics(values):
    n = len(values)
    assert n == 10, "Expected 10 independent seeds"

    average = mean(values)
    standard_deviation = stdev(values)

    # 95% confidence level
    t_critical = 2.262157

    standard_error = standard_deviation / sqrt(n)
    margin = t_critical * standard_error

    return {
        "mean": average,
        "std": standard_deviation,
        "ci95_lower": average - margin,
        "ci95_upper": average + margin
    }


def analyze_market(rows):
    results = []

    scenarios = sorted({row["scenario"] for row in rows})

    for scenario in scenarios:
        selected = [row for row in rows  if row["scenario"] == scenario]

        for metric in MARKET_METRICS:
            values = [float(row[metric])  for row in selected]

            stats = calculate_statistics(values)

            results.append({
                "scenario": scenario,
                "metric": metric,
                "n_seeds": len(values),
                **stats
            })

    return results


def analyze_workers(rows):
    results = []
    groups = {}

    for row in rows:
        scenario = row["scenario"]

        if scenario in ["unequal_savings", "unequal_reversed"]:
            scenario = "unequal_savings_combined"

        savings = int(row["initial_savings"])
        seed = int(row["seed"])
        key = (scenario, savings, seed)
        groups.setdefault(key, []).append(row)

    categories = sorted({(scenario, savings)  for scenario, savings, seed in groups})

    for scenario, savings in categories:
        for metric in WORKER_METRICS:
            values = []

            for key, workers in groups.items():
                if key[:2] == (scenario, savings):
                    seed_average = mean(float(worker[metric])  for worker in workers)

                    values.append(seed_average)

            stats = calculate_statistics(values)

            results.append({
                "scenario": scenario,
                "initial_savings": savings,
                "metric": metric,
                "n_seeds": len(values),
                **stats
            })

    return results


def main():
    folders = sorted(RESULTS_DIR.glob("financial_robustness_2*"))

    if not folders:
        raise FileNotFoundError("No financial robustness results found.")

    folder = folders[-1]

    market_rows = load_csv(folder / "market_results.csv")
    worker_rows = load_csv(folder / "worker_results.csv")

    market_statistics = analyze_market(market_rows)
    worker_statistics = analyze_workers(worker_rows)

    save_csv(folder / "market_statistics.csv", market_statistics)

    save_csv(folder / "worker_statistics.csv", worker_statistics)

    print("Statistical analysis completed.")
    print("Market runs:", len(market_rows))
    print("Worker records:", len(worker_rows))
    print("Results saved in:", folder)
    print("\nMarket payments:")

    for row in market_statistics:
        if row["metric"] == "average_payment":
            print(f"{row['scenario']}: " f"{row['mean']:.4f} " f"+/- {row['std']:.4f}")


if __name__ == "__main__":
    main()