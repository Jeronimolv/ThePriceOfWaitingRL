import csv
import numpy as np
import config

from storage import (MODELS_DIR, RESULTS_DIR, create_run_id, save_csv, save_json)


RUNS = {
    "equal_savings": {"run_id": "equal_savings_20261210_210806_131989",
        "savings": [5, 5]
    },
    "unequal_savings": {"run_id": "unequal_savings_20261210_210813_091095",
        "savings": [2, 8]
    },
    "unequal_reversed": {"run_id": "unequal_reversed_20261210_210819_663525",
        "savings": [8, 2]
    }
}

STATE_LABELS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9-12", "13-20", "21-30", "31+"]

def analyze_policy(q_table, epsilon):
    actions = np.asarray(config.ACTIONS)

    assert q_table.shape == (config.N_STATES, len(actions))

    results = []

    for state in range(config.N_STATES):
        q_values = q_table[state]

        greedy_indices = np.flatnonzero(q_values == q_values.max())

        greedy_bids = actions[greedy_indices]

        policy = np.full(len(actions), epsilon / len(actions))
        policy[greedy_indices] += ((1 - epsilon) / len(greedy_indices))

        expected_bid = policy @ actions
        sorted_q = np.sort(q_values)
        q_gap = sorted_q[-1] - sorted_q[-2]

        results.append({
            "state": state,
            "savings": STATE_LABELS[state],
            "greedy_bids": greedy_bids.tolist(),
            "expected_bid": expected_bid,
            "max_q": q_values.max(),
            "q_gap": q_gap
        })

    return results

def analyze_run(name, run_id, initial_savings):
    history_path = (
        RESULTS_DIR
        / run_id
        / "state_summary.csv"
    )

    with open(history_path, encoding="utf-8") as file:
        history = {
            (int(row["worker"]), int(row["state"])): row
            for row in csv.DictReader(file)
        }

    results = []

    for worker in range(2):
        q_table = np.load(
            MODELS_DIR
            / run_id
            / f"worker_{worker}_q_table.npy"
        )

        policy_results = analyze_policy(q_table, config.EPSILON_MIN)

        for row in policy_results:
            state = row["state"]
            historical = history[(worker, state)]

            historical_bid = (float(historical["average_bid"])  if historical["average_bid"]  else None)

            results.append({
                "scenario": name,
                "run_id": run_id,
                "worker": worker,
                "initial_savings": initial_savings[worker],
                "visits": int(historical["visits"]),
                "historical_average_bid": historical_bid,
                **row
            })

    return results

def main():
    run_id = create_run_id("financial_policy_analysis")

    results = []

    for name, run in RUNS.items():
        rows = analyze_run(name, run["run_id"], run["savings"])

        results.extend(rows)

        print(f"\n--- {name.upper()} ---")

        for worker in range(2):
            worker_rows = [
                row for row in rows
                if row["worker"] == worker
            ]

            print(f"\nWorker {worker}", f"- Initial savings: {run['savings'][worker]}")

            print("State | Visits | Historical | " "Greedy | Expected | Q-gap")

            for row in worker_rows:
                historical = row["historical_average_bid"]

                historical_text = (f"{historical:.3f}"  if historical is not None  else "N/A")

                print(
                    row["savings"],
                    row["visits"],
                    historical_text,
                    row["greedy_bids"],
                    round(row["expected_bid"], 3),
                    round(row["q_gap"], 3),
                    sep=" | "
                )

    save_json(f"{run_id}/configuration.json",
        {
            "source_runs": RUNS,
            "epsilon": config.EPSILON_MIN,
            "actions": config.ACTIONS,
            "state_labels": STATE_LABELS
        }
    )

    save_json(f"{run_id}/policy_analysis.json", results)

    save_csv(f"{run_id}/policy_analysis.csv", results)

    print("\nResults saved in:", f"results/{run_id}/")

if __name__ == "__main__":
    main()