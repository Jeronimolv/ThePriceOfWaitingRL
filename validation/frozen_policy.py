import numpy as np
import config

from environment import LaborMarket
from agent import Worker
from validation.exploitability import (calculate_exploitability)
from storage import (MODELS_DIR, create_run_id, save_json, save_csv)


def load_workers(source_run, epsilon, seed=42):
    workers = []

    for i in range(2):
        worker = Worker(seed=seed + 58 + i)

        worker.Q = np.load(
            MODELS_DIR
            / source_run
            / f"worker_{i}_q_table.npy"
        )

        worker.epsilon = epsilon
        workers.append(worker)
    return workers

def get_policy(worker, state=0):

    n_actions = len(config.ACTIONS)
    q_values = worker.Q[state]

    greedy_actions = np.flatnonzero(q_values == q_values.max())

    policy = np.full(n_actions, worker.epsilon / n_actions)

    policy[greedy_actions] += ((1 - worker.epsilon) / len(greedy_actions))

    return policy

def evaluate_frozen_policies(source_run, epsilon=0.0, n_episodes=1000, seed=42):

    env = LaborMarket(seed=seed)
    workers = load_workers(source_run, epsilon, seed)

    original_q = [worker.Q.copy()  for worker in workers]

    total_rewards = np.zeros(2)
    visits = np.zeros((2, len(config.ACTIONS)), dtype=int)

    total_bids = 0
    total_rounds = 0
    state = 0

    for episode in range(n_episodes):
        env.reset()
        env.balances = np.full(2, config.MAX_DAYS * config.DAILY_EXPENSE)

        for day in range(config.MAX_DAYS):
            actions = [worker.select_action(state)  for worker in workers]

            bids = [config.ACTIONS[a]  for a in actions]

            _, rewards, terminated, _ = env.step(actions)

            assert not terminated

            total_rewards += rewards
            total_bids += sum(bids)
            total_rounds += 1

            for i, action in enumerate(actions):
                visits[i, action] += 1

    # Verify that no learning occurred
    for i, worker in enumerate(workers):
        assert np.array_equal(worker.Q, original_q[i])

    empirical_rewards = total_rewards / total_rounds
    empirical_policies = (visits / total_rounds)

    exact_policies = [get_policy(worker)  for worker in workers]

    exploitability = calculate_exploitability( exact_policies[0], exact_policies[1])

    return {
        "epsilon": epsilon,
        "total_rounds": total_rounds,
        "average_bid": total_bids / (2 * total_rounds),
        "average_payment": empirical_rewards.sum(),
        "empirical_rewards": empirical_rewards,
        "empirical_policies": empirical_policies,
        "exact_policies": exact_policies,
        "exploitability": exploitability,
        "q_tables_unchanged": True
    }

def main():
    source_run = ("static_multi_agent_market_" "20261208_230742_317160")

    run_id = create_run_id("frozen_policy")
    results = []
    rows = []

    for epsilon in [0.0, 0.05]:
        result = evaluate_frozen_policies(source_run, epsilon=epsilon, n_episodes=1000, seed=500)

        results.append(result)
        analysis = result["exploitability"]

        row = {
            "epsilon": epsilon,
            "total_rounds": result["total_rounds"],
            "average_bid": result["average_bid"],
            "average_payment": result["average_payment"],
            "theoretical_payment": (
                analysis["expected_reward_0"]
                + analysis["expected_reward_1"]
            ),
            "regret_0": analysis["regret_0"],
            "regret_1": analysis["regret_1"],
            "nash_conv": analysis["nash_conv"]
        }

        rows.append(row)

        print("\n--- FROZEN POLICY EVALUATION ---")

        for key, value in row.items():
            print(f"{key}: {value}")

        print("Exact policies:")
        print(np.round(result["exact_policies"], 4))

        print("Empirical policies:")
        print(np.round(result["empirical_policies"], 4))

        print("Empirical rewards:")
        print(result["empirical_rewards"])

        print("Best response Worker 0:", analysis["best_response_bid_0"])

        print("Best response Worker 1:", analysis["best_response_bid_1"])

    save_json(
        f"{run_id}/configuration.json",
        {
            "experiment": "Frozen policy evaluation",
            "source_run": source_run,
            "actions": config.ACTIONS,
            "epsilon_values": [0.0, 0.05],
            "learning_enabled": False,
            "financial_constraints": False,
            "n_episodes": 1000,
            "max_days": config.MAX_DAYS,
            "environment_seed": 500,
            "worker_seeds": [558, 559]
        }
    )

    save_json(f"{run_id}/evaluation.json", results)
    save_csv(f"{run_id}/summary.csv", rows)

    print("\nResults saved in:", f"results/{run_id}/")


if __name__ == "__main__":
    main()