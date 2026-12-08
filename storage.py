import csv
import json
import numpy as np
import config

from pathlib import Path
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"


def create_run_id(experiment_name):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{experiment_name}_{timestamp}"


def save_csv(filename, rows):
    path = RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("No results to save")

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return path


def json_converter(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(f"Unsupported type: {type(value)}")


def save_json(filename, data):
    path = RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=json_converter)

    return path


def save_matrix(filename, matrix):
    path = RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt( path, matrix, delimiter=",", fmt="%.8f")

    return path


def save_q_table(filename, q_table):
    path = MODELS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, q_table)

    return path


def save_figure(filename, figure):
    path = FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig( path, dpi=300, bbox_inches="tight")

    return path

def save_training_results(run_id, workers, metrics, configuration):
    save_json(f"{run_id}/configuration.json", configuration)

    rows = []

    for episode in range(len(metrics.episode_lengths)):
        row = {
            "episode": episode + 1,
            "average_bid": metrics.average_bids[episode],
            "average_payment": metrics.average_payments[episode],
            "episode_length": metrics.episode_lengths[episode],
            "bankruptcy": metrics.bankruptcies[episode]
        }

        for i in range(len(workers)):
            row[f"worker_{i}_reward"] = (metrics.episode_rewards[episode][i])

        rows.append(row)

    save_csv(f"{run_id}/episode_metrics.csv", rows)

    summary = { # Save aggregate results
        "total_episodes": len(metrics.episode_lengths),
        "total_days": sum(metrics.episode_lengths),
        "average_bid": np.mean(metrics.average_bids),
        "average_payment": np.mean(metrics.average_payments),
        "average_episode_length": np.mean(metrics.episode_lengths),
        "bankruptcy_rate": np.mean(metrics.bankruptcies)
    }

    save_json(f"{run_id}/summary.json", summary)

    for i, worker in enumerate(workers):
        save_q_table(f"{run_id}/worker_{i}_q_table.npy", worker.Q)
        save_matrix(f"{run_id}/worker_{i}_q_table.csv", worker.Q)
        save_matrix(f"{run_id}/worker_{i}_visits.csv", metrics.visits[i])

        save_json(
            f"{run_id}/worker_{i}_policy.json",
            {
                "actions": config.ACTIONS,
                "final_epsilon": worker.epsilon,
                "greedy_bids": [[config.ACTIONS[a]  
                                 for a in np.flatnonzero(q_values == q_values.max())]
                                    for q_values in worker.Q],
                "state_visits": metrics.get_state_visits(i),
                "action_visits": metrics.visits[i].sum(axis=0)
            }
        )

    print("Results saved in:", f"results/{run_id}/")
    print("Models saved in:", f"models/{run_id}/")