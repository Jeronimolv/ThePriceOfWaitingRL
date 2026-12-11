import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures" / "final"

ROBUSTNESS_DIR = (
    RESULTS_DIR
    / "financial_robustness_20261211_035505_819500"
)

STATIC_DIR = (
    RESULTS_DIR
    / "static_multi_agent_market_20261208_230742_317160"
)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})

BLUE = "#4477AA"
ORANGE = "#EE7733"

def load_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def get_mean(rows, scenario, metric, savings=None):
    for row in rows:
        if row["scenario"] != scenario:
            continue

        if row["metric"] != metric:
            continue

        if savings is not None:
            if int(row["initial_savings"]) != savings:
                continue

        return float(row["mean"])

    raise ValueError(f"Statistics not found: {scenario}, {metric}")


def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")

    plt.close(fig)
    print("Figure saved:", filename)


def moving_average(values, window=100):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_savings_inequality(worker_rows):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))

    metrics = [
        ("average_bid", "Average bid", 1),
        ("average_reward", "Daily reward", 1),
        ("win_rate", "Win rate (%)", 100),
        ("bankruptcy_rate", "Bankruptcy rate (%)", 100)
    ]

    for ax, (metric, label, scale) in zip(axes.flat, metrics):
        poor_mean = get_mean(worker_rows, "unequal_savings_combined", metric, savings=2)
        rich_mean = get_mean(worker_rows, "unequal_savings_combined", metric, savings=8)

        means = [poor_mean * scale, rich_mean * scale]

        bars = ax.bar(["Poor", "Rich"], means, color=[ORANGE, BLUE], width=0.55)

        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylabel(label)
        ax.set_ylim(0, max(means) * 1.18)

        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    save_figure(fig, "figure_1_savings_inequality.png")


def plot_learning_dynamics():
    rows = load_csv(STATIC_DIR / "episode_metrics.csv")

    episodes = np.array([int(row["episode"])  for row in rows])

    bids = np.array([float(row["average_bid"])  for row in rows])

    payments = np.array([float(row["average_payment"])  for row in rows])

    window = 100
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(episodes[window - 1:], moving_average(bids, window), label="Average bid", color=BLUE)
    ax.plot(episodes[window - 1:], moving_average(payments, window), label="Average payment", color=ORANGE)

    nash_payments = [
        3.230769,
        3.428571,
        3.251613,
        3.544304
    ]

    ax.axhspan(min(nash_payments), max(nash_payments), color="gray", alpha=0.18, label="Symmetric Nash payment range")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Bid / Payment")
    ax.set_ylim(0, 8)

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    save_figure(fig, "figure_2_learning_dynamics.png")

def plot_market_competition(market_rows):
    fig, ax = plt.subplots(figsize=(9, 5))

    configurations = [
        (
            "2 workers",
            [5, 20, 30],
            [
                "equal_savings",
                "two_workers_savings_20",
                "two_workers_savings_30"
            ],
            BLUE
        ),
        (
            "5 workers",
            [5, 10, 20, 30],
            [
                "five_workers_savings_5",
                "five_workers_savings_10",
                "five_workers_savings_20",
                "five_workers_savings_30"
            ],
            ORANGE
        )
    ]

    for label, savings, scenarios, color in configurations:
        means = [get_mean(market_rows, scenario, "average_payment")  for scenario in scenarios]

        ax.plot(savings, means, marker="o", linewidth=2, color=color, label=label)

        for x, y in zip(savings, means):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", color=color)

    ax.axhline(2, color="gray", linestyle="--", label="Minimum permitted bid")

    ax.set_xlabel("Initial savings per worker")
    ax.set_ylabel("Average market payment")

    ax.set_xticks([5, 10, 20, 30])
    ax.set_ylim(0, 6)

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    save_figure(fig, "figure_3_market_competition.png")


def plot_financial_survival(market_rows):
    savings = [5, 10, 20, 30]
    scenarios = [f"five_workers_savings_{value}"  for value in savings]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    metrics = [
        (
            "average_episode_length",
            "Average episode duration (days)",
            1,
            30
        ),
        (
            "bankruptcy_rate",
            "Market bankruptcy rate (%)",
            100,
            100
        )
    ]

    for ax, (metric, label, scale, maximum) in zip(axes, metrics):

        means = [
            get_mean(market_rows, scenario, metric) * scale  for scenario in scenarios
        ]

        bars = ax.bar([str(value) for value in savings], means, color=BLUE, width=0.6)

        ax.bar_label(bars, fmt="%.2f", padding=4)

        ax.set_xlabel("Initial savings per worker")
        ax.set_ylabel(label)

        ax.set_ylim(0, maximum * 1.12)

        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    save_figure(fig, "figure_4_financial_survival.png")



def main():
    market_rows = load_csv(ROBUSTNESS_DIR / "market_statistics.csv")

    worker_rows = load_csv(ROBUSTNESS_DIR / "worker_statistics.csv")

    plot_savings_inequality(worker_rows)
    plot_learning_dynamics()
    plot_market_competition(market_rows)
    plot_financial_survival(market_rows)

    print("\nAll final figures generated.")
    print("Figures saved in:", FIGURES_DIR)


if __name__ == "__main__":
    main()