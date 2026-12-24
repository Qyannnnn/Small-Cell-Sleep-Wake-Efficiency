# DF-DRL-ASM: Energy-Efficient Sleep-Wake Scheduling for Small Cell Base Stations Using Federated Deep RL

Final-year project code (CP2, BCS, Sunway University). In a two-tier 5G network, one always-active macro base
station (MBS) covers five small cell base stations (SBSs), each serving 10 indoor users. Every SBS has its own
reinforcement-learning agent that chooses, every 1 ms, between the Active mode and three advanced sleep modes
(SM1-SM3). The agents share what they learn by federated averaging (FedAvg) every 2,000 steps. The study compares
federated against independent DDQN, then three federated algorithms (DDQN, PPO, Tabular Q-learning), against an
Always ACTIVE baseline.

This repository holds only the code, settings and results of the final experiments in the report.

## Folders

```
train.py              TRAINING   train the 5 agents of one run (one algorithm, one seed)
test.py               TESTING    test trained agents, or Always ACTIVE, on the test seeds
run_experiment.py     the whole final experiment: training -> testing -> Always ACTIVE on the training episodes
collect_results.py    raw results folder -> final-results/ (one row per episode, models, configs)

environment/          the ENVIRONMENT: the 5G network simulation in ns-3 / 5G-LENA (C++)
  main.cc               network setup: base stations, users, 5G-LENA radio, core network, one episode
  training_controller.h one 1 ms step: packets, SINR, power, state, action mask and reward terms
  sleep_modes.h         ACTIVE / SM1 / SM2 / SM3: power, switching times, action mask
  formulas.h            state and reward equations
  mbs_queue.h           MBS offloading queue
  packet_diagnostics.h  optional packet logs for checking the simulator
dfdrl/                the AGENTS and the learning framework (Python)
  agents/               DDQN, PPO, Tabular Q-learning and the Always ACTIVE baseline
  config.py             every setting in one place (network, reward weights, training)
  simulator.py          starts the environment and talks to it step by step
  reward.py             reward of one SBS from its five terms
  federated.py          FedAvg at the MBS
  trainer.py / evaluator.py / runner.py / recorder.py   training loop, testing, one episode, log files
plots/                the Chapter 4 graphs: training_graphs.py, testing_graphs.py
layouts/              user positions (ue_positions.csv) and the script that makes them
patches/              the changes to ns-3 and 5G-LENA (build only this project; sleep gate in the scheduler)
tests/                checks of the formulas, reward, DDQN, decay schedule and experiment settings
final-results/        the results of the report: per-episode data, final models, configs, graphs, tuning, calibration
```

## How it works

```
environment/ (C++, ns-3.40 + 5G-LENA v2.6)                 dfdrl/ (Python)
1 MBS + 5 SBSs x 10 users                --state, mask,    one agent per SBS: DDQN / PPO / Tabular Q-learning
  per SBS each 1 ms: state (10 inputs),     reward -->     FedAvg every 2,000 steps (federated) or none
  action mask, reward terms, sleep-mode  <--action--       (independent)
  power and timing, MBS offloading
```

The two programs exchange one line per step through a standard input/output pipe.

Main classes, in the order one step uses them:

| Class | File | Role |
| --- | --- | --- |
| `NetworkConfig`, `TrainConfig` | `dfdrl/config.py` | All settings in one place |
| `Trainer` | `dfdrl/trainer.py` | Runs the training episodes and FedAvg rounds |
| `EpisodeRunner` | `dfdrl/runner.py` | One episode: state -> actions -> reward, step by step |
| `Ns3Simulator` | `dfdrl/simulator.py` | Starts the environment (`network-simulation`) and reads its state lines |
| `Agent` -> `DDQNAgent`, `PPOAgent`, `QLearningAgent` | `dfdrl/agents/` | One agent per SBS (same interface) |
| `FedAvgServer` | `dfdrl/federated.py` | Weighted average of the agent models |
| `RewardFunction` | `dfdrl/reward.py` | The reward from the five terms |
| `Evaluator` | `dfdrl/evaluator.py` | Tests trained models on the test seeds |
| `NrTrainingController` | `environment/training_controller.h` | Inside ns-3: packets, SINR, power, state and reward each 1 ms |
| `SmallCell`, `MacroCell`, `AsmEnvironment` | `environment/sleep_modes.h` | Sleep modes, timing, action mask and power model |

Each main file is split into numbered sections (`# 1. ...` in Python, `// 1. ...` in C++), so it can be read from
top to bottom.

## Final settings (as in Chapter 3 of the report)

- Network (`dfdrl/config.py`, `NETWORK`): MBS 43 dBm on its own 20 MHz carrier (3.6 GHz); SBSs 23 dBm on one shared
  20 MHz carrier (3.5 GHz), 100 m from the MBS; SISO; round-robin scheduler; 3GPP UMi with outdoor-to-indoor loss.
- Traffic: Poisson arrivals of 1,500-byte packets; 50 ms packet lifetime; SBS buffer 100 packets; MBS offloading
  rate 2 packets per ms with a queue limit of 20 packets.
- Reward weights (energy, throughput, loss, delay, switching) = (1, 2, 3, 2, 0.2), R_ref = 18.4 Mbit/s.
- Training: 1,000 episodes of 128 steps, load drawn from U(0.3, 2.0) per episode, seeds 13, 10013, 20013, 30013,
  40013, FedAvg every 2,000 steps. Hyperparameters: `run_experiment.py` (section 1).
- Testing: the final model of each run on 150 unseen test seeds (simulator seed 91000 + k) at load 0.3.
- No external dataset is used: all traffic is generated by the simulator from the seeds above.

## Build

ns-3.40 with 5G-LENA (`contrib/nr`) v2.6, and this repository at `scratch/fyp-gym-bridge`. From the ns-3 root:

```bash
git -C contrib/nr apply ../../scratch/fyp-gym-bridge/patches/3-5g-lena-sleep-gate.patch
git apply scratch/fyp-gym-bridge/patches/1-build-only-this-project.patch scratch/fyp-gym-bridge/patches/2-scratch-no-subfolders.patch
./ns3 configure --disable-examples --disable-tests --build-profile=optimized -- -DFYP_ONLY_SCRATCH=ON
./ns3 build network-simulation
```

Python 3.12 in `.venv/` inside this folder with PyTorch 2.14, NumPy 2.5, pandas 3.0 and Matplotlib 3.11.

Checks, run from this folder:

```bash
PYTHONPATH=. .venv/bin/python tests/check_reward.py
PYTHONPATH=. .venv/bin/python tests/check_decay.py
PYTHONPATH=. .venv/bin/python tests/check_imports.py
PYTHONPATH=. .venv/bin/python tests/test_ddqn.py
g++ -std=c++17 -I. tests/test_formulas.cc -o /tmp/test-formulas && /tmp/test-formulas
# the experiment script uses exactly the final settings (a short smoke run, then compare with final-results/configs)
.venv/bin/python run_experiment.py --out results/smoke --smoke && PYTHONPATH=. .venv/bin/python tests/check_smoke_run.py results/smoke
```

## Run

```bash
# 1. the whole final experiment (4 methods x 5 seeds, tests, Always ACTIVE replay); finished runs are skipped
.venv/bin/python run_experiment.py --out results/final
# 2. one row per episode, final models and configs -> final-results/
.venv/bin/python collect_results.py --run-dir results/final
# 3. the Chapter 4 graphs and number tables -> final-results/graphs/
.venv/bin/python plots/training_graphs.py
.venv/bin/python plots/testing_graphs.py
```

Test one of the final models in `final-results/models/` (PPO acts by sampling its policy):

```bash
.venv/bin/python test.py --models final-results/models/fed-ppo-seed13 --sample-actions --load 0.3 --episodes 150 \
    --seed 91000 --output results/check/fed-ppo-seed13
```

Hyperparameter tuning (report Section 3.5.5) was run before the final experiment with an earlier version of the code;
its result tables are in `final-results/tuning/`.

## Final results (`final-results/`)

The raw results folder is about 60 GB (step logs and simulator logs), so it is not in Git. `final-results/` keeps
what the report needs:

| Folder | Content |
| --- | --- |
| `data/training_episodes.csv` | One row per training episode of every final run and of Always ACTIVE on the same episodes |
| `data/test_episodes_load0.3.csv` | One row per test episode (150 test seeds) of every final model and of Always ACTIVE |
| `models/<method>-seed<s>/agent-<i>.pt` | The final model of each SBS agent (the tested model) |
| `configs/` | `experiment.json` and the settings of every final training run |
| `graphs/training`, `graphs/testing` | Chapter 4 figures, `tables.txt` (Table 4.1) and `test_stats.txt` (Tables 4.2-4.4) |
| `tuning/` | Result tables of the hyperparameter tuning (Section 3.5.5, Table 3.6) |
| `calibration/` | Scripts and summaries of the calibrations behind Appendix A and Table 4.9 |

Values over the last 100 training episodes and over the test seeds are the mean of the per-episode values, averaged
over the five seeds or models.

| Method (test, load 0.3) | SBS energy saving | EE (Mbit/J) | Packet drop | User SINR | Reward |
| --- | --- | --- | --- | --- | --- |
| Federated PPO | 87.3% | 1.556 | 3.8% | 19.7 dB | 346.5 |
| Federated DDQN | 79.3% | 1.030 | 4.3% | 20.4 dB | 322.7 |
| Federated Tabular Q-learning | 52.8% | 0.679 | 3.8% | 20.6 dB | 273.7 |
| Always ACTIVE | 0% | 0.211 | 0.95% | 22.2 dB | 224.5 |

In training, Federated DDQN reached a higher and more consistent reward than Independent DDQN (370, seeds 357-382,
against 326, seeds 259-392).

## Limitations

- Simulation only: one fixed layout of 5 SBSs and 50 indoor users, synthetic Poisson traffic, modelled power.
- The methods were tested at a light load (0.3) only.
