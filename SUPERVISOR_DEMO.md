# Supervisor demonstration — 12 October 2026

Meeting: 13 October 2026. Branch: `development/cp2-nr-validation-20261012`. Changes are uncommitted for review. **Fallback demonstration: the integrated NR/DDQN loop works, but the physical sleep-service fix is not implemented or validated.**

## Implemented today

Added optional `--nr-diagnostics` to the existing trainer and complete `transitions.jsonl` evidence: seven inputs, selected masked action, five reward components, weighted reward, next state, live packet/delay/power metrics, modeled interval energy, training loss and optimizer updates. Added bounded deterministic sleep harnesses and an independent evidence verifier. No DDQN algorithm, CP2 formula, normalization, action space, power value, traffic parameter, timer, queue limit, deadline or NR scheduler behavior was changed. StartingMcsDl=1 and adaptive MCS are verified in every installed scheduler's diagnostic CSV.

Architecture exercised: real 5G-LENA NR radio → UE UDP receiver/C++ packet accounting → seven-value observation and five CP2 components → Python Double DQN → masked SBS action → C++ FSM/application gate/TxPower → next live NR observation. Seven SBS agents and one FedAvg event were also exercised.

## Why no unsafe radio gate was inserted

A return before `StartTxDataFrames` would suppress RF while discarding already-dequeued fragments and leaving announced grants/HARQ state unresolved. MAC dequeues RLC through `NotifyTxOpportunity` (`contrib/nr/model/nr-gnb-mac.cc:1198`); PHY consumes a scheduled burst (`nr-gnb-phy.cc:1291`) and starts RF (`:1556`). Scheduler HARQ timers increment and erase expired processes (`nr-mac-scheduler-ns3.cc:1097–1111`). Stopping future scheduling alone cannot retract grants already queued in PHY. These paths do not expose a coordinated service-pause/cancel/replay API. A correct change needs allocation cancellation/defer, preservation of MAC/RLC fragments, coordination of DCI/UE expectations and HARQ lifetime, and wake replay. A PHY-only drop, delayed burst with stale DCI, or synthetic reception/ACK is not a safe fix. Following the requested fallback, none was applied. This is an implementation blocker for the quick gate, not proof that a coordinated adapter is impossible.

## Deterministic sleep tests: real traces

One SBS, 20 UEs, seed 13, load 1, 80 steps per case. All-active outputs match the no-diagnostics control exactly.

| Case | Timers/dwell/application gate | New RF starts while unavailable | PHY suppression | Wake recovery | Generated/delivered/dropped/waiting | Mean RX delay (ms) | Modeled SBS energy (J) |
|---|---|---:|---|---|---|---:|---:|
| active | PASS | 0 | PASS (ACTIVE control) | PASS | 318/306/0/12 | 3.486 | 1.271500 |
| sm1 | PASS | 3 | FAIL | PASS | 318/306/0/12 | 3.537 | 1.265867 |
| sm2 | PASS | 14 | FAIL | PASS | 318/306/0/12 | 3.723 | 1.253025 |
| sm3 | PASS | 18 | FAIL | PASS | 318/264/42/12 | 7.446 | 1.102800 |
| sm3-queued-stack | PASS | 209 | FAIL | PASS | 318/229/77/12 | 11.527 | 0.908800 |
| sm1-inflight | PASS | 23 | FAIL | PASS | 318/306/0/12 | 3.682 | 1.257933 |

SM1 deactivation/wake are 35.5 µs each, minimum dwell 71 µs; observed first dwell 964.5 µs. SM2 deactivation/wake 500 µs each, minimum dwell 1 ms; observed dwell 1.5 ms. SM3 deactivation/wake 5 ms each, minimum dwell 10 ms; observed dwell 10 ms. Application sends during unavailable intervals: zero in every case. Control frames remain present. Wake recovery means observed new ACTIVE PHY frames and UDP receptions after each wake, not lossless stack-pause validation.

All generated packets reconcile as delivered + drops + pending. No send failures, expiries or late receptions occurred in these deterministic tests; drops were overflow (42 in SM3, 77 in queued-stack SM3). Pending end-of-run records are retained as pending, not counted as radio losses. The SM1-inflight case preserves one legitimate reception whose successful PHY frames preceded sleep, while seven other unavailable-time receptions have mixed pre-sleep and unavailable-time frames.

`overnight/supervisor-demo-20261012/phases.csv` separates deactivation, steady sleep and wake-up. SM3 steady-sleep failure is demonstrated by the queued-stack case (115 new frames), even though its simpler test drains before steady sleep. Raw `nr-radio.csv`, `nr-timeline.csv`, `nr-tb.csv` and `reception-attribution.csv` under each case support the results. `sleep-verification.csv` and `summary.csv` provide compact accounting.

## Preliminary live training evidence

| Run | Topology | Steps | Generated/delivered/drops/pending | DDQN updates | Mean training loss | Mean RX delay (ms) | Modeled SBS energy (J) |
|---|---|---:|---|---|---:|---:|---:|
| single | 1 SBS / 4 UEs | 128 | 58/55/0/3 | [65] | 0.106011 | 8.132 | 0.924770 |
| seven | 7 SBS / 1 UE each | 80 | 349/205/24/120 | [17, 17, 17, 17, 17, 17, 17] | 0.246048 | 11.754 | 3.706115 |

Both use seed 13 and load 0.1. Single-agent training exercised all four actions, changed network parameters, and produced 65 finite optimizer losses. Repeating without NR diagnostics gives exactly identical transition evidence. Seven agents each updated 17 times; FedAvg at step 80 used sample counts [80,80,80,80,80,80,80], and saved online networks are exactly equal. That event occurred at the end: post-aggregation NR policy operation and full NR federation remain unvalidated. This is a smoke demonstration, not convergence or energy-efficiency evidence.

Single-agent drops: zero. Seven-agent drops: 24 deadline expiries, zero overflow, zero send failures. All totals reconcile. Radio suppression remains FAIL (59 and 110 new unavailable-time PHY frames, respectively); therefore sleep rewards and deliveries cannot establish valid policy performance.

## Actual state → action → reward → next state

From single-agent step 85:

```json
{
  "episode": 0,
  "step": 85,
  "agent": 0,
  "state": [
    0.0181873273104,
    0.140000000596,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0
  ],
  "action": 1,
  "mask": [
    1,
    1,
    1,
    1
  ],
  "components": {
    "energy": 0.719127314815,
    "throughput": 0.7,
    "loss": 0.0,
    "delay": 0.270373097143,
    "switching": 0.0071
  },
  "reward": 1.1473342176719998,
  "next_state": [
    0.0163685940206,
    0.0,
    0.875372767448,
    0.333333343267,
    0.0,
    0.0,
    1.0
  ],
  "next_mask": [
    1,
    1,
    0,
    0
  ],
  "done": false,
  "metrics": {
    "sinr_db": 25.014911,
    "sinr_samples": 64,
    "delivered_packets": 7,
    "arrivals": 0,
    "drops": 0,
    "waiting": 0,
    "power_w": 7.16685,
    "queue_start": 7,
    "delivered_delay_sum_s": 0.094630584,
    "waiting_age_sum_s": 0,
    "transition_s": 3.55e-05,
    "mode_changed": 1,
    "transition_duration_s": 3.55e-05
  },
  "modeled_energy_j": 0.007166850000000001,
  "training_loss": 0.05224323272705078,
  "optimizer_updates": 22
}
```

State order: estimated traffic, backlog occupancy, SINR, mode, remaining dwell, remaining transition, MBS capacity. Mode encoding is 0/⅓/⅔/1 for ACTIVE/SM1/SM2/SM3. SINR is the existing latest callback value with engineering clipping; MBS capacity is still the unmeasured placeholder 1.0.

The selected action is SM1. Reward = energy + throughput − 3×loss − delay − 0.2×switching = 1.147334217672. Seven delivered packets have mean delay 13.518655 ms; interval power is 7.16685 W and modeled interval energy is 0.00716685 J. Loss is 0.0522432327 at optimizer update 22. Deliveries during this SM1 interval are real UDP receptions but cannot demonstrate correct physical sleep suppression.

## Exact commands

Run from `/home/saman/ns-allinone-3.40/ns-3.40-codex`. Output directories must be new; existing evidence is preserved.

```bash
./ns3 build fyp-nr-train -j 4
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/test-ddqn-methodology.py

# These were the commands used for the saved sleep tests:
python3 scratch/fyp-gym-bridge/overnight/supervisor-demo-20261012/run.py
python3 scratch/fyp-gym-bridge/overnight/supervisor-demo-20261012/analyze.py

# For a fresh sleep reproduction, specify a new output directory:
python3 scratch/fyp-gym-bridge/overnight/supervisor-demo-20261012/run.py --output scratch/fyp-gym-bridge/outputs/sleep-reproduction-new
python3 scratch/fyp-gym-bridge/overnight/supervisor-demo-20261012/analyze.py --input scratch/fyp-gym-bridge/outputs/sleep-reproduction-new

scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/train-ddqn.py --backend nr --transport pipe --agents 1 --sbs 1 --ues-per-sbs 4 --steps 128 --episodes 1 --seed 13 --load 0.1 --nr-diagnostics --max-wall-seconds 120 --output scratch/fyp-gym-bridge/outputs/supervisor-nr-single-20261012

scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/train-ddqn.py --backend nr --transport pipe --agents 7 --sbs 7 --ues-per-sbs 1 --steps 80 --episodes 1 --seed 13 --load 0.1 --fedavg-interval 80 --nr-diagnostics --max-wall-seconds 150 --output scratch/fyp-gym-bridge/outputs/supervisor-nr-seven-20261012

scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/train-ddqn.py --backend nr --transport pipe --agents 1 --sbs 1 --ues-per-sbs 4 --steps 128 --episodes 1 --seed 13 --load 0.1 --max-wall-seconds 120 --output scratch/fyp-gym-bridge/outputs/supervisor-nr-single-repeat-20261012

scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/overnight/supervisor-demo-20261012/verify-demo.py
```

Change only the output path to rerun training without overwriting saved evidence. The verifier intentionally checks the saved paths above. The local Python environment supplies NumPy/PyTorch; it is not committed or distributed.

## Passed and incomplete

PASS: targeted NR build; five focused DDQN/FedAvg tests; real bidirectional training protocol; seven state values; five reward values and weighted arithmetic; legal masks; optimizer updates; deterministic repeat; basic seven-agent aggregation; timing/dwell/application-gate accounting; actual wake recovery; packet conservation and modeled power arithmetic.

FAIL: zero new user-data PHY starts during unavailable intervals. No fix is claimed.

Incomplete: coordinated physical SBS sleep adapter; actual MBS offloading; measured MBS capacity; per-UE robust SINR state definition; post-FedAvg NR behavior; full NR federation and policy/convergence/energy-efficiency validation. No long training, PPO/Q-learning comparison, commit or push was performed. The preserved original installation was not modified.

## Presentation material and example verification

See [SUPERVISOR_PRESENTATION.md](SUPERVISOR_PRESENTATION.md) for the concise meeting summary, three plots and one exact reproduction command for the shortest recorded successful integrated run. Plots use the existing 128-step single-agent evidence only; no new simulation or training was run to produce them.

The JSON example at step 85 was independently checked against raw C++ observations in `outputs/supervisor-nr-single-20261012/simulator-0.log:101` (previous state) and `:102` (next state, components and metrics), the NR action timeline at 0.584 s, and Python `steps.csv` (optimizer loss/update). Weighted reward was recalculated using the saved configuration. All 128 state transitions passed these checks. See `presentation/example-verification.json` for source hashes and `presentation/prepare-plots.py` for reproduction.
