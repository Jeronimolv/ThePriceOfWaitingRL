# Experimental Results

## Experiment 01 — Baseline Financial Market

**Objective:** Observe the initial behavior of two independent Q-learning agents competing under financial constraints.

**Configuration:** Two workers, equal initial savings of 5 units, 10,000 training episodes, and random seed 42 for the environment.

### Results

| Metric | Value |
|---|---|
| Average bid | 4.5694 |
| Average winning payment | 4.0411 |
| Average episode length | 28.8731 |
| Bankruptcy rate | 5.69% |
| Total simulated days | 288,731 |

The reported averages are calculated across episodes.

### Interpretation

Bids and winning payments exhibit persistent fluctuations throughout training. No clear convergence toward stable bidding strategies was established.

Periods of higher winning payments appear to coincide with lower bankruptcy rates.

### Limitations

The experiment was performed using a single configuration and a single set of random seeds. The observed relationship between payments and insolvency does not establish causality.

---

## Experiment 02 — Fixed Opponent Validation

**Objective:** Verify whether Q-learning can recover analytically optimal strategies against stationary opponents.

Financial constraints were removed by providing sufficient initial savings to prevent insolvency. A single constant observation state was used.

### Configuration

- Seven fixed opponent bids, ranging from 2 to 8.
- Five random seeds: 42, 100, 200, 300, and 400.
- 10,000 episodes per experiment.
- 30 rounds per episode.
- 35 independent training runs.
- 10.5 million simulated rounds.

### Results

| Fixed opponent bid | Success rate | Mean Q-value MAE | MAE standard deviation |
|---|---|---|---|
| 2 | 60% | 2.6407 | 1.3400 |
| 3 | 100% | 0.9886 | 0.4870 |
| 4 | 100% | 1.1708 | 0.6631 |
| 5 | 100% | 1.6349 | 1.2260 |
| 6 | 100% | 1.9002 | 1.3353 |
| 7 | 100% | 2.3092 | 1.2153 |
| 8 | 80% | 3.2442 | 1.8701 |

### Overall Results

- Optimal action recovery: 32 out of 35 experiments.
- Overall success rate: 91.43%.
- Mean Q-value MAE: 1.9841.

An experiment is considered successful when the final greedy action belongs to the set of analytically optimal actions.

The MAE measures the average absolute difference between learned and theoretical Q-values.

### Interpretation

The results provide evidence that the Q-learning implementation generally recovers optimal responses in stationary environments.

The lower success rate against a fixed bid of 2 may be related to the small expected-payoff differences between competing actions and the high variability of rewards.

### Limitations

Perfect optimal-action recovery was not achieved. The constant learning rate, persistent exploration, and stochastic rewards may contribute to the observed errors.

Five seeds per configuration provide preliminary evidence rather than a definitive robustness assessment.

---

## Experiment 03 — Static Multi-Agent Market

### Objective

Investigate whether independent Q-learning agents approximate the theoretical Nash equilibria of the static labor market when financial constraints are removed.

This experiment also provides a reference point for examining the potential effects of financial constraints on learned bidding strategies and wage dynamics.

### Experimental Configuration

- Two independent tabular Q-learning workers.
- One job available per round.
- Available bids ranging from 2 to 8.
- Probabilistic job allocation with an 80/20 ranking rule.
- A single constant observation state.
- Sufficient initial savings to prevent insolvency.
- 10,000 training episodes.
- 30 rounds per episode.
- 300,000 simulated rounds.
- Environment seed: 42.
- Worker seeds: 100 and 101.
- Identical learning hyperparameters to the baseline financial market.

### Aggregate Results

| Metric | Value |
|---|---:|
| Average bid | 5.6455 |
| Average winning payment | 5.2745 |
| Last 1,000 episodes average bid | 5.6879 |
| Last 1,000 episodes average payment | 5.3343 |
| Bankruptcy rate | 0% |
| Episode length | 30 |

### Learned Bidding Distributions

The following table presents the empirical bidding distributions during the final 1,000 training episodes.

| Bid | Worker 0 | Worker 1 |
|---|---:|---:|
| 2 | 0.0428 | 0.0418 |
| 3 | 0.0878 | 0.0871 |
| 4 | 0.1442 | 0.1655 |
| 5 | 0.1558 | 0.1211 |
| 6 | 0.2049 | 0.2142 |
| 7 | 0.1606 | 0.1740 |
| 8 | 0.2041 | 0.1962 |

The final greedy bids were 4 for Worker 0 and 3 for Worker 1.

### Finding 1 — Persistent Strategic Fluctuations

The learning curves exhibit persistent fluctuations in average bids and winning payments throughout training.

These fluctuations remain visible after the exploration rate reaches its minimum value.

This suggests that independent learning may generate non-stationary strategic dynamics even in the absence of financial constraints.

However, the observed

---

## Experiment 04 — Initial Savings Inequality

**Status:** Pending.

**Objective:** Investigate how unequal initial financial reserves affect learned bidding strategies, winning payments, and insolvency.

---

## Experiment 05 — Increased Competition

**Status:** Pending.

**Objective:** Investigate how increasing the number of competing workers influences market outcomes and individual strategies.


## Environment Validation Against Theoretical Payoffs

**Objective:** Verify that the empirical rewards generated by the environment are consistent with the analytical payoff matrices.

### Methodology

All 49 possible bid combinations were evaluated independently. Each combination was simulated 10,000 times, resulting in 490,000 simulated rounds.

The environment was reset between trials, and no reinforcement learning was performed.

### Results

| Metric | Value |
|---|---:|
| Bid combinations | 49 |
| Trials per combination | 10,000 |
| Total simulated rounds | 490,000 |
| Mean absolute error | 0.014180 |
| Maximum absolute error | 0.098400 |
| Root mean squared error | 0.020930 |

### Interpretation

The empirical payoff matrices closely approximate the theoretical payoff matrices. The observed differences are consistent with the stochastic nature of the job allocation mechanism.

The results provide evidence that the environment correctly implements the expected reward structure of the two-worker static market.

### Limitations

This validation examines immediate rewards and probabilistic job allocation. It does not independently establish the economic realism of the model, validate its complete dynamic financial behavior, or verify its behavior with more than two workers.

No formal statistical acceptance threshold was specified before the experiment.

### Stored Results

`results/environment_validation_20261208_224946_679993/`