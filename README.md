# DF-DRL-ASM: Energy-Efficient SBS Sleep/Wake Scheduling with Federated Deep RL

Final-year project code (CP2). Seven small base stations (SBSs) under one macro base station (MBS) each run a
reinforcement-learning agent that picks Active or one of three advanced sleep modes (SM1–SM3) every 1 ms.
The agents share model parameters by federated averaging (FedAvg), coordinated by the MBS. The same framework
is run with three agents: Double DQN (DDQN, proposed), PPO and tabular Q-learning. They are compared with
independent (non-federated) DDQN and an always-Active baseline. Testing uses synthetic loads and real Milan traffic.

## How it works

```
ns-3.40 + 5G-LENA (C++)                              Python
fyp-nr-train  --@FYP {json} per SBS per 1 ms--->   train-ddqn-mbs-experiment.py
  NR network, 1 MBS + 7 SBS, 2 UEs each             7 agents (ddqn-agent.py / rl-agents.py)
  CP2 state (10 inputs), action mask, reward        FedAvg every 1000 steps
  ASM energy/timing model, MBS offloading   <--action per SBS---
```

- **State, mask and reward** follow the CP2 proposal (`methodology-formulas.h`, `asm-env-v2.h`), with reward
  weights w_E, w_R, w_L, w_D, w_C = 1, 1, 3, 1, 0.2.
- **Sleep** stops downlink scheduling in the NR MAC scheduler (`patches/0003-nr-sleep-dl-scheduling-gate.patch`).
  Packets that wait longer than 50 ms are dropped, and traffic of a sleeping SBS is offloaded to the MBS.
- **Traffic**: Poisson arrivals of 1200-byte packets. Training uses a load drawn from U(0.3, 2.0) per episode.
  The Milan test sets a per-SBS load from the Telecom Italia trace (`--sbsLoads`).

## Files

| File | Purpose |
| --- | --- |
| `fyp-nr-train.cc`, `nr-training-controller.h`, `asm-env-v2.h`, `methodology-formulas.h`, `mbs-admission-queue.h` | ns-3 simulator side: network, ASM model, CP2 state/reward/mask |
| `train-ddqn-mbs-experiment.py` | Trainer for all agents (`--algo ddqn\|ppo\|qlearning`), FedAvg (`--fedavg-interval`, 0 = independent) |
| `ddqn-agent.py`, `rl-agents.py` | DDQN agent; PPO and tabular Q-learning agents |
| `evaluate-ddqn.py`, `run-all-active-baseline.py` | Greedy evaluation of a trained run; always-Active baseline (synthetic loads or `--trace`) |
| `grid-search.py` | One grid search for all agents; presets `v4`, `v5`, `v6ppo` record every grid that was run |
| `run-final-experiment.py` | Train methods × seeds, evaluate, verify, plot, comparison tables, all in one results folder |
| `prepare-milan.py` | Milan raw files to per-SBS load traces (`traces/milan-loads.csv`, `traces/milan-week.csv`) |
| `verify-evidence.py` | Recomputes every logged state value and reward term from raw simulator output |
| `plot-results.py`, `make-comparison-table.py` | Graphs 01–17b and comparison tables of a final run |
| `tests/` | Formula, environment and agent tests |
| `patches/` | Changes to ns-3 / 5G-LENA outside this folder |

## Build

Use ns-3.40 with the dependency revisions in `docs/DEPENDENCIES.md`, with this repository at
`scratch/fyp-gym-bridge`. From the ns-3 root:

```bash
for p in 0001-fyp-only-scratch 0002-nr-diagnostic-traces 0003-nr-sleep-dl-scheduling-gate; do
  git apply --check scratch/fyp-gym-bridge/patches/$p.patch && git apply scratch/fyp-gym-bridge/patches/$p.patch
done
./ns3 configure --disable-examples --disable-tests --build-profile=optimized -- -DFYP_ONLY_SCRATCH=ON
./ns3 build fyp-nr-train test-methodology-environment
```

Python 3 with NumPy, pandas, PyTorch and Matplotlib, in `.venv/` inside this folder.

## Run

```bash
# 1. Real-traffic trace (Milan files in "MILAN dataset/", not in Git)
.venv/bin/python prepare-milan.py --days 2013-11-04 2013-11-05 2013-11-06 2013-11-07 2013-11-08 2013-11-09 2013-11-10 \
    --output traces/milan-week.csv
# 2. Grid search for all agents (validation loads only, never the test loads or the trace)
.venv/bin/python grid-search.py --preset v5
# 3. Final experiment with the grid's choices
.venv/bin/python run-final-experiment.py --grid-dir results/grid-v5-qos_<time> --trace traces/milan-week.csv \
    --fedavg-interval 1000 --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn --label 3agents-qos
```

Results go to `results/` (not in Git, about 15–30 GB per run): `final-v<N>-<label>_<YYYYMMDD-HHMM>/` with
`README.txt`, `csv/`, `graphs/`, `verification/`, `training/`, `evaluation/` and `checkpoints/`.
`results/INDEX.txt` lists every folder and whether it is valid. Runs before the MAC sleep gate (patch 0003) are invalid.

## Main result (final-v6-5seeds-week, 5 seeds, Milan 4–10 Nov 2013)

| Method | SBS energy saving, loads 0.1–1.0 | Mean drop | Worst seed and load | Milan week SBS saving | Milan week drop |
| --- | --- | --- | --- | --- | --- |
| Federated DDQN (DF-DRL-ASM) | 46 ± 2% | 3.1% | 17.8% | 58% | 2.0% |
| Federated PPO | 35 ± 12% | 0.9% | 7.1% | 46% | 0.8% |
| Federated Q-learning | 7 ± 5% | 1.7% | 9.3% | 5% | 0.2% |
| Independent DDQN | 47 ± 6% | 2.7% | 17.0% | 60% | 2.3% |

CP2 QoS limit: drop ≤ 5%. Saving is relative to always-Active; ± is the standard deviation over seeds.
DDQN saves the most, PPO keeps drop lowest, and federation gives the same average as independent DDQN with about
three times less spread across training seeds. A lower PPO drop weight (final-v7-ppo-lowwl) gave no extra saving.

## Data and limitations

- Milan data: Telecom Italia Big Data Challenge, "Telecommunications – SMS, Call, Internet – MI", Harvard
  Dataverse (doi:10.7910/DVN/EGZHFV), ODbL. Only the derived load traces in `traces/` are included.
- Two UEs per SBS, fixed association and modelled (not measured) power; the MBS power values are placeholders.
- The CP2 proposal document is not included because it contains personal data.
