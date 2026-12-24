# Hyperparameter tuning (report Section 3.5.5)

The tuning was run before the final experiment, with an earlier version of the code; the tables below are copied
from its logs. The final settings chosen here are the ones in `run_experiment.py` (section 1) and in Table 3.6.

| File | Stage | Chosen |
| --- | --- | --- |
| `1-first-grid-search.txt` | 8 combinations x 3 seeds per algorithm, 370 episodes, validated at loads 0.1 / 0.3 / 0.7 / 1.0 and the overload 1.5 (drop <= 5% rule) | DDQN: learning rate 5e-4, exploration horizon 40,000, Huber loss (the only accepted combination); every PPO and Q-learning combination failed the rule |
| `2-ppo-second-grid.txt` | PPO with value normalisation: 8 combinations of GAE lambda, early stopping and entropy, final network, 300 episodes x 3 seeds | lambda 0.95, no early stopping, entropy 0.01 (all 3 seeds learned without collapsing, highest reward) |
| `3-qlearning-rounds.txt` | Q-learning rounds on the final network: return length, state bins, step size | 8-step return, learning rate 0.02 (round 10A: both seeds saved >= 10% and beat Always ACTIVE; highest reward of the two passing settings) |
