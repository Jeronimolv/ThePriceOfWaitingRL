import numpy as np
import matplotlib.pyplot as plt

from storage import save_figure


def moving_average(values, window=100):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_training(metrics, window=100, run_id=None):
    plots = [
        (metrics.average_bids, "Average bid", "Days", "average_bid.png"),
        (metrics.average_payments, "Average winning payment", "Days", "average_payment.png"),
        (metrics.episode_lengths, "Episode length", "Days", "episode_length.png"),
        (metrics.bankruptcies, "Bankruptcy rate", "Rate", "bankruptcy_rate.png")
    ]

    for values, title, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(10, 4))

        smoothed = moving_average(values, window)
        episodes = np.arange(window, len(values) + 1)

        ax.plot(episodes, smoothed)
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

        fig.tight_layout()

        if run_id is not None:
            save_figure(f"{run_id}/{filename}", fig)

    plt.show()