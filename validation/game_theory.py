import numpy as np
import config

from itertools import combinations
from storage import (create_run_id, save_csv, save_json)

def calculate_payoff(bid, oponnent_bid):
    if bid < oponnent_bid:
        probability =0.8
    elif bid == oponnent_bid:
        probability = 0.5
    else:
        probability =0.2
    return bid * probability

def build_payoff_matrices():
    
    n_actions = len(config.ACTIONS)

    payoff_0 = np.zeros((n_actions, n_actions))
    payoff_1 = np.zeros((n_actions, n_actions))

    for i, bid_0 in enumerate(config.ACTIONS):
        for j, bid_1 in enumerate(config.ACTIONS):
            payoff_0[i, j] = calculate_payoff(bid_0, bid_1)
            payoff_1[i, j] = calculate_payoff(bid_1, bid_0)

    return payoff_0, payoff_1

def show_payoff_matrices():
    payoff_0, payoff_1 = build_payoff_matrices()

    print("Actions:", config.ACTIONS)

    print("Worker 0 payoff matrix:")
    print(np.round(payoff_0, 2))

    print("Worker 1 payoff matrix:")
    print(np.round(payoff_1, 2))

def calculate_best_responses(payoff_0, payoff_1):
    best_responses_0 = np.isclose(payoff_0, payoff_0.max(axis=0, keepdims=True))

    best_responses_1 = np.isclose(payoff_1, payoff_1.max(axis=1, keepdims=True))

    return best_responses_0, best_responses_1

def find_pure_nash_equilibria():
    payoff_0, payoff_1 = build_payoff_matrices()

    br_0, br_1 = calculate_best_responses(payoff_0, payoff_1)

    equilibria = []

    for i, bid_0 in enumerate(config.ACTIONS):
        for j, bid_1 in enumerate(config.ACTIONS):
            if br_0[i, j] and br_1[i, j]:
                equilibria.append({
                    "bid_0": bid_0,
                    "bid_1": bid_1,
                    "payoff_0": payoff_0[i, j],
                    "payoff_1": payoff_1[i, j]
                })

    return equilibria

def show_pure_nash_equilibria():
    equilibria = find_pure_nash_equilibria()

    print("--- PURE NASH EQUILIBRIA ---")

    if not equilibria:
        print("No pure-strategy Nash equilibrium found.")

    else:
        for equilibrium in equilibria:
            print(equilibrium)

    return equilibria

def find_symmetric_mixed_equilibria(tolerance=1e-8):

    payoff, _ = build_payoff_matrices()
    n_actions = len(config.ACTIONS)
    equilibria = []

    for size in range(1, n_actions + 1):
        for support in combinations(range(n_actions), size):
            indices = list(support)
            submatrix = payoff[np.ix_(indices, indices)]

            A = np.block([[submatrix, -np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]])

            b = np.zeros(size + 1)
            b[-1] = 1

            try:
                solution = np.linalg.solve(A, b)

            except np.linalg.LinAlgError:
                continue

            probabilities = solution[:-1]
            value = solution[-1]

            if np.any(probabilities <= tolerance):
                continue

            policy = np.zeros(n_actions)
            policy[indices] = probabilities

            expected_payoffs = payoff @ policy

            if np.any(expected_payoffs > value + tolerance):
                continue

            equilibria.append({
                "policy": policy,
                "value": value,
                "expected_payoffs": expected_payoffs,
                "average_bid": policy @ np.array(config.ACTIONS),
                "average_payment": 2 * value
            })

    return equilibria


def show_mixed_nash_equilibria():

    equilibria = find_symmetric_mixed_equilibria()

    print("--- SYMMETRIC MIXED NASH EQUILIBRIA ---")
    print("Equilibria found:", len(equilibria))

    for i, equilibrium in enumerate(equilibria):
        print(f"\nEquilibrium {i + 1}")

        print("Actions:", config.ACTIONS)

        print("Policy:")
        print(np.round(equilibrium["policy"], 4))

        print("Expected payoffs:")
        print(np.round(equilibrium["expected_payoffs"], 4))

        print("Expected reward per worker:", equilibrium["value"])
        print("Average bid:", equilibrium["average_bid"])
        print("Average winning payment:", equilibrium["average_payment"])

    return equilibria

def save_game_theory_results():
    run_id = create_run_id("game_theory")
    payoff_0, payoff_1 = build_payoff_matrices()
    pure_equilibria = find_pure_nash_equilibria()
    mixed_equilibria = find_symmetric_mixed_equilibria()

    configuration = {
        "experiment": "Static Game Theory",
        "description": (
            "Theoretical analysis of a two-worker "
            "labor market without financial constraints"
        ),
        "n_workers": 2,
        "n_jobs": 1,
        "actions": config.ACTIONS,
        "allocation_probabilities": [0.8, 0.2],
        "tie_probability": 0.5,
        "financial_constraints": False,
        "payoff": "Expected immediate payment",
        "equilibrium_method": "Support enumeration"
    }

    save_json( f"{run_id}/configuration.json", configuration)

    
    for i, matrix in enumerate([payoff_0, payoff_1]):   # Payoff matrices
        rows = []

        for j, bid in enumerate(config.ACTIONS):
            row = {"worker_0_bid": bid}

            for k, opponent_bid in enumerate(config.ACTIONS):
                row[f"worker_1_bid_{opponent_bid}"] = (matrix[j, k])

            rows.append(row)

        save_csv(f"{run_id}/payoff_matrix_{i}.csv", rows)

    best_responses = []

    for j, bid in enumerate(config.ACTIONS):
        rewards = payoff_0[:, j]
        optimal_actions = np.flatnonzero(np.isclose(rewards, rewards.max()))

        best_responses.append({
            "opponent_bid": bid,
            "optimal_bids": [config.ACTIONS[a] for a in optimal_actions],
            "expected_reward": rewards.max()
        })

    save_json(f"{run_id}/best_responses.json", best_responses)

    save_json(f"{run_id}/pure_equilibria.json", pure_equilibria) # Nash equilibria

    save_json(f"{run_id}/mixed_equilibria.json", mixed_equilibria)

    rows = []

    for i, equilibrium in enumerate(mixed_equilibria):
        row = {
            "equilibrium": i + 1,
            "expected_reward_per_worker": equilibrium["value"],
            "average_bid": equilibrium["average_bid"],
            "average_payment": equilibrium["average_payment"]
        }

        for j, bid in enumerate(config.ACTIONS):
            row[f"probability_bid_{bid}"] = (equilibrium["policy"][j])

        rows.append(row)

    if rows:
        save_csv(f"{run_id}/mixed_equilibria.csv", rows)

    summary = {
        "pure_equilibria_found": len(pure_equilibria),
        "symmetric_mixed_equilibria_found": len(mixed_equilibria),
        "limitations": [
            "Static market without financial constraints",
            "Only symmetric mixed equilibria were searched",
            "Singular support systems were skipped"
        ]
    }

    save_json(f"{run_id}/summary.json", summary)

    print("Results saved in:", f"results/{run_id}/")

if __name__ == "__main__":
    show_payoff_matrices()
    show_pure_nash_equilibria()
    show_mixed_nash_equilibria()
    save_game_theory_results()