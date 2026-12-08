# Methodology

## 1. Research Objective

The project investigates how financial reserves, competition, and survival constraints influence bidding strategies and wage dynamics in a simulated labor market using independent tabular Q-learning.

## 2. Baseline Market Configuration

| Parameter | Value |
|---|---|
| Number of workers | 2 |
| Available jobs per day | 1 |
| Available bids | 2–8 |
| Initial savings | 5 units per worker |
| Daily expenses | 1 unit |
| Maximum episode length | 30 days |
| Allocation parameter | 0.25 |

All monetary quantities are expressed in units of daily subsistence expenses.

## 3. Job Allocation

Jobs are allocated probabilistically according to the ranking of submitted bids. Lower bids receive a higher probability of being selected.

With two workers, the lowest bidder wins with probability 0.8 and the highest bidder wins with probability 0.2. In the event of a tie, both workers receive a probability of 0.5.

This mechanism introduces uncertainty into the market and creates a trade-off between the probability of obtaining employment and the payment received.

## 4. Financial Dynamics

Workers incur a fixed daily expense regardless of whether they obtain employment.

Their savings increase when they receive a payment and decrease through daily expenses.

An episode terminates when at least one worker becomes insolvent. Otherwise, the episode is truncated after 30 days.

## 5. Reinforcement Learning

Each worker learns independently using tabular Q-learning and observes only its own discretized savings.

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.1 |
| Discount factor | 0.95 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay | 0.995 |
| Training episodes | 10,000 |

The reward corresponds to the payment received by the worker.

## 6. Validation Methodology

The validation process consists of:

1. Unit testing of the environment, agents, and metrics.
2. Comparing learned strategies against analytically optimal responses to fixed opponents.
3. Repeating experiments across multiple random seeds.
4. Computing theoretical Nash equilibria in a simplified static market.
5. Comparing independent Q-learning with theoretical game-theoretic benchmarks.
6. Introducing financial constraints and initial savings inequality.
7. Increasing the number of competing workers.

## 7. Methodological Limitations

Independent learning creates a non-stationary environment from the perspective of each worker.

Workers do not observe the complete market state.

The constant learning rate and persistent exploration may prevent stable convergence.

The termination of an episode upon the first worker's insolvency creates a shared termination condition that may influence strategic behavior.

The theoretical static game excludes financial constraints and therefore cannot directly characterize equilibria in the full dynamic market.