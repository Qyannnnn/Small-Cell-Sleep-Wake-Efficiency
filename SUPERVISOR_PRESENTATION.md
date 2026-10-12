# Supervisor presentation — 13 October 2026

**Main message:** The live 5G-LENA–C++–DDQN integration is working. A seven-agent FedAvg smoke test also works. This is preliminary implementation evidence, not a validated energy-efficient policy.

## What was implemented and how it interacts

5G-LENA generates real radio observations and UE UDP receptions. The C++ environment tracks application arrivals, backlog, deadlines, transitions and modeled power. It sends seven state values and five reward components through the existing `@FYP` interface. Python DDQN selects an allowed ACTIVE/SM1/SM2/SM3 action, receives the next NR observation, stores the transition and performs optimizer updates. Optional FedAvg averages the seven online networks using sample weights.

The seven state inputs are estimated traffic, backlog occupancy, SINR, SBS mode, remaining dwell, remaining transition and MBS available capacity. MBS capacity remains a placeholder; SINR uses the current engineering normalization/latest callback. The five components are energy, throughput, loss, delay and switching; total reward is energy + throughput − 3×loss − delay − 0.2×switching. No formulas or hyperparameters were changed to prepare this presentation.

## Preliminary results and status

| Area | Evidence | Status |
|---|---|---|
| Live NR/DDQN integration | 1 SBS, 4 UEs, 128 steps: 65 optimizer updates; 58 generated, 55 delivered, 0 drops, 3 pending | Working |
| Seven-agent FedAvg | 7 SBSs, 1 UE each, 80 steps: 17 updates per agent; one aggregation at step 80; saved online networks exactly equal | Smoke test passed |
| Policy training and convergence | Only bounded single-episode runs; no convergence, held-out evaluation or energy-efficiency comparison | Incomplete |
| NR sleep-service suppression | New PHY data starts occur during modeled unavailability despite application gating | Failed; no safe fix implemented |
| Actual MBS offloading | No real SBS-to-MBS service transfer; capacity input not measured | Missing |

Single-agent mean training loss was 0.106011 and mean delivered-packet delay was 8.132 ms. Seven-agent accounting was 349 generated = 205 delivered + 24 deadline expiries + 120 pending. Pending packets at the finite stop time are not automatically radio losses. FedAvg occurred at the final step, so post-aggregation NR behavior and full NR federation remain unvalidated.

## Three figures to show

1. [Training loss versus optimizer update](presentation/plots/ddqn-training-loss.png): 65 actual minibatch losses; updates begin once the replay buffer contains 64 transitions. A short loss trace does not establish convergence.
2. [Selected SBS actions versus step](presentation/plots/sbs-selected-actions.png): all four actions were selected. These are commands, not instantaneous physical modes; transition and dwell constraints apply.
3. [Five reward components and total reward](presentation/plots/reward-components-and-total.png): raw component values and their weighted total, with no smoothing. The loss component is zero in this single-agent run. Energy is modeled; the failed physical sleep behavior prevents claiming verified savings.

Matching PDF files are available for slides and export.

## Verified example to explain aloud

At step 85 the state was `[0.0181873273104, 0.140000000596, 1, 0, 0, 0, 1]`. DDQN selected SM1 (action 1). Components were energy 0.719127314815, throughput 0.7, loss 0, delay 0.270373097143 and switching 0.0071, giving reward **1.147334217672**.

The next state was `[0.0163685940206, 0, 0.875372767448, 0.333333343267, 0, 0, 1]`. Seven packets were received, with zero interval drops and mean delay 13.518655 ms. Modeled interval energy was 0.00716685 J; optimizer update 22 had loss 0.0522432327. These are real recorded values. Deliveries during this interval do not prove correct physical sleep suppression.

The example in `SUPERVISOR_DEMO.md` exactly matches saved transitions. Previous/next state and components are from `outputs/supervisor-nr-single-20261012/simulator-0.log`, lines 101–102. The action is independently recorded in `nr-episode-0-timeline.csv` at 0.584 s. Training loss/update come from `steps.csv`. Verification results and source hashes are in `presentation/example-verification.json`.

## One command for the shortest recorded successful run

The shortest successful integrated run by recorded decision-step count is the **80-step seven-agent NR/FedAvg smoke test**. This command retains its settings and writes a fresh output directory (the directory must not already exist):

```bash
/home/saman/ns-allinone-3.40/ns-3.40-codex/scratch/fyp-holiday/.venv/bin/python /home/saman/ns-allinone-3.40/ns-3.40-codex/scratch/fyp-gym-bridge/train-ddqn.py --backend nr --transport pipe --agents 7 --sbs 7 --ues-per-sbs 1 --steps 80 --episodes 1 --seed 13 --load 0.1 --fedavg-interval 80 --nr-diagnostics --max-wall-seconds 150 --output /home/saman/ns-allinone-3.40/ns-3.40-codex/scratch/fyp-gym-bridge/outputs/supervisor-meeting-reproduction-20261013
```

The existing NR executable must be built as documented in `SUPERVISOR_DEMO.md`. The 128-step single-agent run is the source of the three figures and gives a clearer 65-update loss trace. No new training experiment was run for this presentation.

## Next steps

First implement and verify a coordinated NR downlink pause/resume mechanism that preserves scheduled grants, RLC fragments and HARQ state. Then integrate actual MBS offloading and measured capacity. After service semantics are correct, validate post-FedAvg operation and run controlled multi-seed training/evaluation to assess convergence, QoS and energy savings.

## Reproduce the figures and evidence checks

```bash
/home/saman/ns-allinone-3.40/ns-3.40-codex/scratch/fyp-holiday/.venv/bin/python /home/saman/ns-allinone-3.40/ns-3.40-codex/scratch/fyp-gym-bridge/presentation/prepare-plots.py
```

This reads existing saved run files, checks all 128 transitions and the documented example, and regenerates PNG/PDF plots, `plot-data.csv` and `example-verification.json`. It does not run the simulator or train DDQN. Raw source outputs must remain available locally. No commit or push was made.
