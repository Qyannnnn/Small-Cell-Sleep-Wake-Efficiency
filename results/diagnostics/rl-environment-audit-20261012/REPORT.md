# CP2 / RL environment audit — 2026-10-12

The current system is a working live-NR/DDQN prototype, but it is not yet a complete CP2 federated SBS sleep/wake environment. The main gaps are real MBS offloading and utilization, faithful sleep-mode network-service effects, mode encoding and unspecified state/reference definitions. Keep StartingMcsDl=1 with adaptive MCS; no further NR scheduler work is recommended.

Scope: read-only source audit plus existing unit/evidence checks. No source or behavior changed, no NR simulation or training experiment started, and no access/modification to the original ns-3.40 directory. Report and test artifacts were written only inside ns-3.40-codex.

## Authority and implementation path

Authoritative local reference: `scratch/CP2_methodology_reference.docx`. `cp2-source-excerpts.txt` preserves extracted Word/OMML text, with zero-based paragraph identifiers including tables. The older `METHODOLOGY_FORMULA_AUDIT.md` and `CODEX_OVERNIGHT_REPORT.md` were checked against the document and current source, not treated as independent specifications.

The current NR path is:

`fyp-nr-train.cc` → `NrTrainingController` → modeled ASM FSM plus actual UE UDP receptions/SINR → C++ state/mask/five components → stdio or ns3-gym → Python per-agent weighted reward/DDQN → optional Python FedAvg.

This follows the intended split: C++ computes components, Python combines the declared weights and learns. `GymReward()` returns zero by design; the custom trainer uses per-SBS components, not that scalar. A generic Gym learner consuming only the scalar would receive no useful reward. The verified transport is stdio; the CP2-specified ns3-gym path is implemented but lacks successful end-to-end evidence in the preserved runs.

## All seven state variables

All continuous outputs are clipped to [0,1]. Clipping alone does not establish CP2 validity: input meaning and reference values must also match.

| Variable | CP2 definition | Current NR implementation and input source | Status |
|---|---|---|---|
| Traffic demand | P661: EMA `(1−α)λ_previous + α A`; P662: `min(λ/λ_max,1)` | Controller line 106 uses raw arrival-count EMA, α=0.1; lines 83/173 divide by 15 packets per 1 ms interval. Arrivals are environment-generated continuous Poisson traffic, not measured NR capacity. | Formula form matches; numeric α and λ_max are undocumented engineering choices in CP2. Raw EMA is kept separate from normalized output. |
| Buffer occupancy | P665–666: `B=B_SBS+B_MBS`, then `min(B/B_max,1)` | Controller lines 38/83 count owned pending records / 50. Records include unsent and already-sent/in-flight packets; no MBS queue exists in NR. | Partial. This is application outstanding backlog, not a measured local/MBS queue sum or MAC/RLC occupancy. The logical backend does sum separate owned SBS/MBS queues (`asm-env-v2.h:655`). |
| SINR | P669: desired received power / (noise + co-channel interference) | Real `DlDataSinr` callback, converted to dB; latest positive sample of any owned UE retained (`nr-training-controller.h:141–144`). Normalization is `clip((dB+10)/40)`. | Measurement present; CP2 gives no normalization bounds/equation or per-cell UE/time aggregation rule. Current mapping/aggregation is not established as exact CP2. |
| Operating mode | P683–684: one-hot ACTIVE/SM1/SM2/SM3 | `asm-env-v2.h:572` returns mode index / 3: 0, 1/3, 2/3, 1. | Explicit discrepancy from CP2. The older audit labels scalar mode a previously approved deviation; that does not make it the document's formula. Seven semantic variables expand to ten numerical inputs with CP2 one-hot, also confirmed by P1092–1093. Do not silently change the current 7-input DDQN or checkpoints. |
| Remaining dwell time | P686/P688: remaining minimum dwell / 10 ms | `asm-env-v2.h:539–545`: modeled timer / 0.010 s, zero in ACTIVE/after expiry. | Matches denominator and modeled timer semantics. |
| Remaining transition time | P691/P692: remaining physical transition / 5 ms | `asm-env-v2.h:552–557`: modeled remaining time / 0.005 s; zero outside transitions. | Matches. No deactivation+wake double normalization. |
| MBS free capacity | P695–698: `(C_max−C_used)/C_max = 1−ρ_MBS`; ρ from 5G-LENA | NR controller lines 85/173 force 1.0. Internal modeled MBS capacity is configured to zero at line 36. Logical backend uses consumed packet-service units (`asm-env-v2.h:279`). | Missing actual NR input. Constant 1.0 cannot be represented as measured available capacity, particularly when no offload path exists. |

State evidence: controller lines 83 and 173; `asm-env-v2.h:510–583`. In the recent MCS-1 all-active log, the SINR feature saturates at 1 in **1,046/1,400** SBS observations (74.7%). That is a normalization/observability issue for the RL state, not a reason to tune NR scheduling. Missing SINR maps to the same zero feature as sufficiently poor SINR; sample availability/age is logged diagnostically but not represented separately in the seven semantic variables.

## All five reward components and normalization

Let `clip` mean clipping to [0,1]. The helper implements the following selected detailed CP2 equations without substituting served/demand or another objective:

| Component | Detailed CP2 equation used | Current inputs and compliance |
|---|---|---|
| Energy saving E | P761: `clip((22.7−P_avg)/(22.7−1.1))` | `methodology-formulas.h:7`. Correct arithmetic, including ACTIVE-idle savings. P_avg is modeled electrical watts; utilization input is a throughput proxy, and transition power is assumed 11.7 W. Therefore energy inputs are partial, not physical measurements. |
| Throughput R | P770–773: `b_served=b_SBS+b_MBSoffload`; `min((b_served/Δt)/R_ref,1)` | Helper lines 8–10; NR received payload bits / 0.001 s / 96 Mb/s. Only actual on-time UDP reception counts. SBS-owned MBS-delivered bits are absent because offloading is absent. R_ref=96 Mb/s is a fixed engineering reference, not measured capacity. |
| Packet loss L | P789–791: `d=d_overflow+d_expiry`; `min(d/max(1,Q_start+A),1)` | Helper lines 12–13. Correct available-packet denominator; controller captures start backlog and arrivals. Overflow is never-sent admission loss; expiry is an application deadline outcome, not a PHY loss counter. Each tracked packet has one terminal accounting outcome. |
| Delay D | P802: `min((sum delivered delays + sum waiting ages)/(D_max*(N_served+N_wait)),1)` | Helper lines 15–17. Original arrival timestamps preserved; dropped packets excluded; empty set returns 0 as a boundary convention. D_max=50 ms. Waiting includes in-flight ledger records, so queue meaning must be settled consistently with B. |
| Switching C | P825: `1[physical mode changed] * full transition duration / 5 ms` | Helper line 19; controller line 123. Charged once on physical completion, not every transition interval: SM1 0.0071, SM2 0.1, SM3 1. |

Overall reward follows P753: `w_E E + w_R R − w_L L − w_D D − w_C C`. Python `train-ddqn.py:121` uses `[1,1,3,1,0.2]`. The scalar reward is not clipped to [0,1]; only components are normalized. The document provides symbolic weights and mentions an F6 profile (P959), but does not supply a clear numeric F6 mapping. The existing weight vector is therefore a configuration choice, not an independently verified exact CP2 constant.

Draft ambiguities must be documented rather than silently resolved anew:

- P782 uses arrivals-only loss; the implementation follows the later backlog-plus-arrivals formula P791.
- P802 already normalizes delay by D_max; applying P803 again would double-normalize. Current implementation applies P802 once.
- P827 proposes binary switching, whereas P825 and its accompanying duration description support the implemented duration cost.
- P872 says feasible mask=0, contradicting the explicit mask definition P744 and constraints. Current mask=1 feasible is consistent with those definitions.
- Traffic notation uses the normalized symbol in both recurrence and division; code maintains a raw EMA and a normalized observation separately.

No equation, weight or normalization was changed during this audit. CP2 does not define numeric EMA alpha, traffic reference, throughput reference, queue size, deadline, base arrival rates, transition watts or SINR scaling bounds. Keep the current values visible as provisional configuration rather than inventing document authority for them.

## Where inputs come from

**From live NR/ns-3:** UE addressing/serving configuration; data SINR; actual UDP reception count and receiver time; diagnostic TB MCS/TBLER/corruption. The radio simulator governs delivered traffic, but the environment uses reception events, not a manually substituted radio service rate.

**From the environment:** Poisson traffic; admitted packet ownership/IDs; original arrival time; unsent/in-flight backlog; overflow and deadline outcomes; raw EMA; ASM modes/masks/timers; modeled power; normalization and reward components. ns-3 Simulator time supplies the event clock; the arrival/deadline semantics remain environment-defined.

**Placeholders/missing:** MBS utilization/free capacity; real MBS offload service; actual split SBS/MBS logical queue observations; documented SINR aggregation/scaling; SBS resource-utilization input for ACTIVE power. The logical backend's 12/22 dB SINR and packet-per-step service budgets are test-model values, not NR observations. Its modeled MBS queues do not establish actual NR offloading.

## ACTIVE, SM1–SM3, timing and energy

| Mode | Steady power | Deactivation | Minimum dwell | Wake |
|---|---:|---:|---:|---:|
| ACTIVE | 11.7–22.7 W | — | — | — |
| SM1 | 7.00 W | 35.5 µs | 71 µs | 35.5 µs |
| SM2 | 1.95 W | 0.5 ms | 1 ms | 0.5 ms |
| SM3 | 1.10 W | 5 ms | 10 ms | 5 ms |

These constants match CP2 Table 4 (`asm-env-v2.h:49–79`). ACTIVE idle/full are energy accounting conditions, not separate actions. Four actions remain 0–3.

The modeled FSM is substantially implemented:

- Physical mode changes on transition completion, with deactivation and wake phases distinct (`asm-env-v2.h:680–779`). Dwell starts at completion, not request.
- Ongoing transitions allow only their target; dwell blocks departure; direct sleep-to-sleep changes are blocked; traffic/SINR/MBS capacity do not hard-mask otherwise feasible actions (`asm-env-v2.h:465–504`). This matches P743–747.
- The 1 ms decision interval coexists with fractional timers. SM1 dwell can finish before the next decision, as CP2 P631–632 allows. SM3's earliest uninterrupted ACTIVE→SM3→ACTIVE cycle is 5+10+5=20 ms.
- NR wake availability is restored by a fractional completion event (`nr-training-controller.h:124–129`). Mode/dwell/transition observations remain decision-boundary FSM values. This integration is code-supported but still needs dedicated NR sleep/wake acceptance evidence after the environment gaps are addressed.

**Network-service fidelity is partial.** `SetAvailable` stops new application sends and reduces SBS TxPower from 23 to −20 dBm. It does not deactivate the NR device or stop its existing RLC/MAC queues and control activity. Sent records remain in the network, and Receive accepts any valid on-time packet regardless of current sleep mode. Some post-switch arrivals may legitimately come from transmissions made before sleep, but the current implementation does not establish that all later user-plane transmissions stop during sleep/transition. This must be verified before interpreting energy/QoS benefits. SM1–SM3 currently share the same radio gate; their distinctions are modeled power, dwell and transition timing.

**Power accounting:** CP2 P739 requires `P_ACTIVE=P_idle+ρ(P_full−P_idle)` and P765 requires interval-average transition/steady power. Current controller lines 108–110 use that algebra but set ρ to clipped on-time delivered throughput / 96 Mb/s; logical code uses served packets / fixed capacity. These are service proxies, not measured resource utilization. A decoded packet lost to the deadline still consumes radio resources, so delivery-based power can underestimate busy-but-unsuccessful intervals. ACTIVE partial-interval utilization versus whole-interval throughput also needs an explicit averaging contract. The transition/steady time weighting is implemented; 11.7 W transition power is an assumption absent from CP2. Example logical SM1 entry average is 7.16685 W and its unit test passes.

No RF dBm-to-electrical-watt substitution is used. Modeled SBS power is sufficient for the primary CP2 energy metric once inputs are validated; physical hardware measurement is not required. Explicit cumulative SBS joules/bit-per-joule frozen-evaluation reporting is not yet integrated into the trainer. CP2's optional secondary total-network energy additionally needs an established MBS power model (P635–644), not an arbitrary MBS watt constant.

## Actual MBS offloading and capacity: incomplete

The NR runner explicitly attaches each UE to its owner SBS (`fyp-nr-train.cc:329`). No UE is attached to the MBS for application traffic. There is no alternative bearer/route/reassociation or service request that sends sleeping-SBS packets through the MBS; no shared capacity admission rule or measured MBS resource accounting is wired into the controller.

The logical backend has per-origin FIFO MBS queues, sticky ownership/timestamps, shared modeled capacity and round-robin service (`asm-env-v2.h:665,859`). These are useful test infrastructure. It moves every local queued packet to the MBS queue when deactivation is accepted, and new unavailable-cell arrivals also enter it. Awake SBS service reads only its local queue, so a capacity-rejected residual cannot currently be recovered from the MBS queue by the awake SBS. CP2 P649/P706 require insufficient-capacity residuals to remain associated with the sleeping SBS and be serviceable after wake; P1081 separately asks for sticky successfully offloaded packets. Distinguishing accepted offload from local fallback is therefore an unresolved integration requirement, not permission to reset ownership or timestamps.

Required completion: a fixed supported offload rule using real NR service; measured shared MBS utilization and admission accounting; separate accepted-offload versus local-residual states; original owner/arrival/packet identity across moves; source-specific SBS/MBS delivery attribution; combined owned occupancy/expiry; wake recovery; and exact one-terminal-outcome accounting without duplicate send/delivery.

CP2 P649 highest-RSRP association also differs from the fixed owner attachment; P1089 refers to fixed-home UEs. Define immutable ownership separately from mutable serving cell and document the intended association/offload rule before changing topology behavior.

## Seven-agent DDQN and FedAvg

**Implemented:** seven independent online/target networks, local replay buffers and Adam optimizers; masked exploration/greedy selection; masked online argmax plus target evaluation; terminal bootstrap suppression and MSE (`ddqn-agent.py:128–257`). The trainer routes one local state/component row to each agent. With `--agents 7 --sbs 7`, each SBS has its own learner. Defaults are one agent and two UEs/SBS, so default invocation is not the final architecture; the other six SBSs remain ACTIVE in the one-agent case (`train-ddqn.py:41–43,105–108`).

**Prior evidence:** seven-agent NR smoke ran with only two UEs/SBS and no federation (`overnight/nr-seven-smoke-seed13/config.json`). Seven-agent full-140-UE NR learning plus federation has no successful evidence. Existing checkpoints predate the current MCS-1 environment and do not establish a policy validated for it.

**FedAvg arithmetic exists:** `train-ddqn.py:11–18` averages online parameters with n_i/sum(n_j), broadcasts online weights, and leaves local replay buffers/targets/optimizer states independent, consistent with CP2's online-parameter aggregation. It executes only when `--fedavg-interval` is nonzero and more than one agent exists. The default disables federation. Counts are current replay-buffer lengths (`train-ddqn.py:127–129`); synchronous agents normally have equal lengths, producing a uniform average. CP2's precise meaning of n_i (retained samples versus new round samples) needs documentation; current implementation does not track per-round contribution counts. Saturated buffers lose information about unequal cumulative contributions.

FedAvg arithmetic unit tests pass. Two actual aggregation events at steps 100 and 200 exist on the logical backend. The recorded NR FedAvg attempt failed before useful observations. The coordinator is Python, logically representing the MBS; no simulated parameter upload/download or communication-cost model exists. CP2 requires the aggregator role; modeling its wireless transfer overhead is a separate scope decision, not necessarily a blocker for logical FedAvg.

Additional methodology discrepancies/gaps:

- CP2 Algorithm 1 P892 synchronizes targets by global decision step. `ddqn-agent.py:253–257` synchronizes every 200 optimizer updates. With batch 64 and one update/step, first sync is control step 263 rather than 200. Legacy reports describe this as an approved convention; it remains a document-versus-implementation difference to record, not silently change.
- The trainer's linear epsilon formula matches CP2's form, but evaluates it before incrementing global_step, giving a one-step indexing offset from P868. Numeric epsilon settings are configuration.
- Replay capacity is 10,000; CP2 Algorithm 3 grid candidates are 25,000/50,000. No grid search or numeric F6 profile selection is implemented. Preserve the existing algorithm/config until these choices are reviewed.
- Checkpoint saving exists, but full restart/resume state (replay, counters and RNG) and a dedicated frozen-greedy no-learning evaluator are missing. CP2 Algorithm 2 explicitly requires frozen weights and no replay learning/target sync/FedAvg.
- ns3-gym code exists, but reset/step/reward transport and full seven-agent exchange still need end-to-end validation. The tested stdio backend remains usable for initial environment checks.

## Remaining overflow and suitable loads

The MCS-1 seed-13 all-active 200-step experiment generated 8,419 packets, delivered 6,339, dropped 1,756 at admission and 47 by expiry, and ended with 277 outstanding. Application drop fraction is **21.42%**; 97.39% of its drops are overflow. This is already high with no RL sleep actions. It therefore cannot serve as a clean low-congestion training validation baseline or meet CP2's illustrative 5% grid-search QoS threshold (P959). Do not attribute that baseline loss to DDQN or resume NR optimization.

| Load | Initial use and evidence |
|---|---|
| 0.1 | Best evidenced low-load environment/service test: previous 200-step MCS-0 run had zero drops and receptions for every UE. MCS-1 at this load has not been run. This load is in CP2 evaluation P920, but outside formal training U(0.3,2.0); use it only as an explicitly labeled diagnostic/smoke test. |
| 0.3 | Lowest CP2 training load; preferred candidate for initial bounded learning validation after a short MCS-1 all-active baseline confirms headroom. Currently unmeasured, not declared safe. |
| 0.5 | Next intermediate training/test candidate, also unmeasured; first establish its no-sleep baseline with unchanged traffic/buffer/deadline. |
| 1.0 | Existing measured stress case with 21.42% drops. Retain as a stress/evaluation scenario, not the initial proof of a healthy environment. |
| 1.5 and 2.0 | Higher-load CP2 stress/evaluation scenarios; no evidence establishes their baseline QoS. Defer until offloading/capacity/accounting are complete. |

Formal CP2 training remains the specified episode load U(0.3,2.0), implemented when trainer `--load 0` is selected. Fixed smoke loads do not replace that methodology. No load parameter, traffic distribution, packet size, buffer or deadline was changed by this audit, and no new load runs were started.

## Prioritized implementation checklist

| Priority | Feature | Current status | Reviewable next acceptance criterion |
|---|---|---|---|
| P0 | CP2 specification contract | Partial | Record authoritative loss/delay/switch alternatives, mode encoding versus tensor dimension, SINR normalization/aggregation, numeric references/weights, target-sync clock, n_i interpretation and residual offload semantics. No invented equations or silent interface migration. |
| P0 | Real NR offload + MBS capacity | Missing in NR; modeled in logical backend | One owned packet demonstrably delivered by MBS during SBS sleep; capacity-saturated residual remains recoverable on wake; measured free-capacity state falls under shared load; original timestamps and ownership preserved. |
| P0 | Sleep/wake service adapter | Partial | Mode/transition timeline agrees with send availability; no new SBS user-plane service while unavailable except properly attributed pre-switch transmissions; exact wake completion and minimum dwell; leave NR scheduler algorithm alone. |
| P1 | State observations and energy inputs | Partial | Finalize CP2 state contract; replace constant MBS capacity and validate queue meaning; obtain utilization for ACTIVE power using an agreed interval definition; report assumptions for transition watts. |
| P1 | Reward arithmetic/packet ownership | Completed arithmetic; partial inputs | Retain shared five equations. Add real offload cases, combined queues, no-arrival expiry, partial transition intervals and exact one-outcome checks using NR observations. |
| P1 | Short low-load baseline | Partial evidence | MCS-1 0.1 environment check, then 0.3/0.5 headroom checks if authorized; all 140 UEs covered; no changes to traffic/buffer/deadline. |
| P2 | Seven local DDQN agents | Implemented; partially validated | Explicit 7 agents/7 SBSs/20 UEs, brief live-NR run, one independent replay/update/checkpoint per SBS, masks respected; no convergence claim. |
| P2 | FedAvg integration | Implemented; logical validation only | Brief seven-agent live-NR aggregation with logged contribution counts; demonstrate weighted average/broadcast and independent replay/targets. Define whether Python is the sufficient logical MBS coordinator. |
| P2 | ns3-gym integration | Implemented; unverified end-to-end | Verify observation shapes, reset/step/done and per-agent reward-component transport; never use zero scalar GymReward as the learned reward. |
| P3 | Frozen evaluation + reproducibility | Missing/partial | Frozen greedy evaluation with no learning/aggregation; paired repeated-seed ALWAYS ACTIVE, DDQN and DDQN+FedAvg; power/J, throughput, loss, delay, bit/J, mode dwell and switching metrics. |
| P3 | Formal hyperparameter/weight study | Missing | Run only after environment acceptance; preserve CP2 training distribution, candidate grid and documented F6 definition. |

**Completed foundations:** real per-UE NR downlink and UDP delivery/SINR observations; provisional MCS 1/adaptive NR configuration; four-action FSM/table/masks and fractional modeled timing; shared five-component arithmetic; packet ownership/time/expiry logging; masked DDQN core; online FedAvg arithmetic; checkpoint/logging infrastructure.

**Partially implemented:** queue/service/power observation semantics, CP2 normalization/encoding, physical sleep service gating, transport validation, seven-agent full-topology learning, FedAvg sample-count semantics and NR execution, cumulative energy/evaluation infrastructure.

**Missing:** real MBS offload/capacity feedback and residual recovery integration, verified full-topology NR federation, dedicated frozen evaluation/restart pipeline, and formal matched research experiments. Primary implementation order is environment acceptance → seven agents → FedAvg → frozen evaluation; further NR scheduler tuning is outside the current task.

## Verification performed in this audit

- Recompiled and ran existing formula expected-value tests: passed.
- Ran existing logical methodology/FSM checks: passed, including SM1 fractional power and SM3 transitions/dwell/masks.
- Ran five existing DDQN/FedAvg arithmetic unit tests: passed. These are unit checks, not training experiments.
- Reran the existing saved-evidence verifier: passed, including six prior run directories and two logical FedAvg events.
- Independently recalculated all five reward components plus EMA/backlog states for 1,400 SBS observations from the current MCS-1 log: passed. SINR saturation count is in `current-nr-formula-check.log`.

These passes demonstrate correct implemented arithmetic and previously executed pipeline behavior. They do not validate unavailable MBS observations, unsupported offloading, physical sleep suppression, or undocumented CP2 choices. No behavioral changes were applied.
