# Theoretical Analysis

## 1. Static Labor Market

The static market is a simplified version of the labor market in which two workers compete for a single job without financial or survival constraints.

Each worker can submit an integer bid between 2 and 8.

## 2. Expected Payoff

The expected payoff of a worker is its submitted bid multiplied by its probability of obtaining the job.

The probability is:

- 0.8 when its bid is lower than the opponent's bid.
- 0.5 when both bids are equal.
- 0.2 when its bid is higher than the opponent's bid.

## 3. Best Responses

A best response is an action that maximizes a worker's expected payoff given the opponent's strategy.

| Opponent bid | Optimal response | Maximum expected payoff |
|---|---|---|
| 2 | 8 | 1.6 |
| 3 | 2 or 8 | 1.6 |
| 4 | 3 | 2.4 |
| 5 | 4 | 3.2 |
| 6 | 5 | 4.0 |
| 7 | 6 | 4.8 |
| 8 | 7 | 5.6 |

## 4. Pure-Strategy Nash Equilibrium

A pure-strategy Nash equilibrium is a combination of deterministic actions in which neither worker can increase its expected payoff by unilaterally changing its action.

An exhaustive examination of the 49 possible action combinations revealed no pure-strategy Nash equilibrium.

The probabilistic allocation mechanism allows best-response cycles. For example, workers may successively underbid each other until a low bid is reached, at which point submitting a high bid becomes preferable.

This property provides a possible theoretical explanation for oscillatory behavior during learning, but does not establish that the learning agents actually follow such cycles.

## 5. Mixed-Strategy Nash Equilibria

A mixed strategy is a probability distribution over available actions.

In a mixed-strategy Nash equilibrium, no worker can improve its expected payoff by unilaterally changing its probability distribution.

Four symmetric mixed-strategy equilibria were identified using support enumeration.

| Bid | NE 1 | NE 2 | NE 3 | NE 4 |
|---|---|---|---|---|
| 2 | 0 | 0 | 0 | 0 |
| 3 | 0.8718 | 0.7619 | 0.8602 | 0.6976 |
| 4 | 0 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0.0900 |
| 6 | 0.0256 | 0.1905 | 0.0430 | 0.1069 |
| 7 | 0.1026 | 0 | 0.0860 | 0.0338 |
| 8 | 0 | 0.0476 | 0.0108 | 0.0717 |

### Equilibrium Market Outcomes

| Equilibrium | Average bid | Average winning payment | Reward per worker |
|---|---|---|---|
| NE 1 | 3.4872 | 3.2308 | 1.6154 |
| NE 2 | 3.8095 | 3.4286 | 1.7143 |
| NE 3 | 3.5269 | 3.2516 | 1.6258 |
| NE 4 | 3.9944 | 3.5443 | 1.7722 |

In all four identified equilibria, workers predominantly submit a bid of 3 while occasionally submitting higher bids.

## 6. Purpose of the Theoretical Benchmarks

These equilibria provide mathematical reference points for evaluating the strategies learned through independent Q-learning.

They allow us to investigate whether learning agents approximate game-theoretic predictions or exhibit alternative strategic dynamics.

## 7. Limitations

The identified equilibria are symmetric equilibria of the static market.

The enumeration procedure considers non-singular support systems. Other symmetric or asymmetric equilibria have not been ruled out.

Financial reserves, insolvency, and state-dependent strategic decisions are excluded from this theoretical benchmark.