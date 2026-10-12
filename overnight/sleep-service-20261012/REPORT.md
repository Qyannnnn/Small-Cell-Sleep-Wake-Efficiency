# SBS sleep/wake validation — actual NR, 2026-10-12

**Overall P0 result: FAIL for all three sleep modes.** Modeled transition/dwell timing, application-send gating and modeled energy arithmetic pass. Actual new NR user-plane transmissions continue while the SBS is marked unavailable, including during steady SM3 with queued traffic. A low TxPower setting is not a service-off mechanism.

No behavioral fix or MBS offloading was implemented. Changes are passive diagnostics: packet byte tags, PHY packet-burst observation, configured-power/availability and modeled-interval logs. No scheduler behavior, DDQN, CP2 reward formulas, traffic parameters, queue limit or deadline changed. All writes stayed in ns-3.40-codex. The original ns-3.40 directory was not modified.

## Deterministic tests

Each run uses one test SBS, 20 associated UEs, seed 13/run 1, load 1, 80 control steps (80 ms of traffic after the existing 500 ms warm-up). The existing unused always-active MBS remains in the topology; it carries no application traffic. Traffic is the unchanged 4,200 packets/s Poisson process for SBS0 with 1,200-byte packets, 50 outstanding records and a 50 ms deadline.

StartingMcsDl=1, FixedMcsDl=false and NrMacSchedulerTdmaRR are verified in every diagnostic run's `nr-scheduler.csv`. Actions are deterministic text input; no DDQN or training is invoked. Each run completes in about 3.8–4.7 wall seconds.

- Primary SM1/SM2/SM3 tests: ACTIVE until simulation time 0.520 s, request the specified sleep, wake at the first feasible control decision, then ACTIVE through 0.580 s.
- Queued-stack SM3 challenge: repeat SM3 once more at 0.541 s, one millisecond after the first wake has released the held application backlog. This changes only the action sequence, not traffic. It exercises data already committed to the SBS path and entering/queued within the NR stack during the second sleep.
- Pre-sleep in-flight SM1 check: sleep at 0.510 s, chosen from the all-active trace so a completed pre-sleep PHY transmission produces UDP reception just afterward. This explicitly checks that post-sleep reception alone is not classified as leakage.
- Matched all-active runs with and without diagnostics: **all 81 @FYP snapshots are identical**, including state, components, counters and delay sums. Byte tags add no on-wire bytes and do not change packet size, RNG draws or scheduling.

Reproduction: `run.py` creates new folders and refuses to overwrite existing results; individual cases can be selected with `--only`. Commands/actions and execution results are saved in each folder. For a new full reproduction, place the harness in a fresh sibling folder under overnight.

## Transition, dwell and administrative availability

| Mode | Deactivation | Minimum dwell | Observed steady sleep before wake request | Wake duration | Application unavailable window |
|---|---:|---:|---:|---:|---|
| SM1 | 35.5 µs | 71 µs | 964.5 µs | 35.5 µs | 0.520000–0.5210355 s |
| SM2 | 0.5 ms | 1 ms | 1.5 ms | 0.5 ms | 0.520000–0.522500 s |
| SM3 | 5 ms | 10 ms | 10 ms | 5 ms | 0.520000–0.540000 s |

SM2's extra 0.5 ms dwell results from the 1 ms decision grid: its minimum expires at 0.5215 s, so the next feasible wake decision is 0.522 s. No timing constant was increased. SM3's queued-stack second window is 0.541–0.561 s, with steady sleep 0.546–0.556 s.

The modeled transition fractions sum to the exact table durations; observed application gate restoration matches wake completion within 1 ns. Masks prohibit ACTIVE during ongoing deactivation/minimum dwell and allow the chosen earliest wake decision. SM1's sub-ms dwell has no intervening control decision; its observed dwell exceeds the specified minimum.

These are **modeled FSM times and measured administrative gate times**, not evidence that NR hardware actually entered distinct SM1/SM2/SM3 states. Those states currently all apply the same NR TxPower setting. `interval_model` rows describe the FSM endpoint at `interval_end_s`, not an instantaneous mid-interval mode snapshot. `availability` rows record actual Simulator times when the send gate changes.

Timing sources: `asm-env-v2.h:60–79`, `ActionMask:465`, `AdvanceTransition:734`; controller wake event `nr-training-controller.h:128–135`.

## PASS/FAIL by phase

All timer/dwell/mask checks and application-send-gate checks pass. No Send is accepted while administratively unavailable. Configured TxPower is −20 dBm during every unavailable transmission and returns to 23 dBm at wake completion.

| Mode/test | Deactivation: new data frames | Steady sleep: new data frames | Waking: new data frames | Timer/gate checks | Actual NR suppression |
|---|---:|---:|---:|---|---|
| SM1, primary | 0 | **3** | 0 | PASS | **FAIL** |
| SM2, primary | **1** | **7** | **6** | PASS | **FAIL** |
| SM3, primary | **18** | 0 | 0 | PASS | **FAIL** |
| SM3, queued-stack second cycle | **63** | **115** | **13** | PASS | **FAIL in every phase** |
| SM1, pre-sleep in-flight check | 0 | **23** | 0 | PASS | **FAIL during steady sleep** |

Every counted unavailable data frame contains tagged application traffic; these are not merely control-plane or empty scheduled frames. Existing UE TB traces confirm successful decoding for 1/10/14 unavailable frames in primary SM1/SM2/SM3, respectively. In the challenged second SM3 cycle, 53/95/12 frames successfully decode during deactivation/steady sleep/waking.

Observed zero starts in the tiny SM1 transition windows do not independently prove a transmission veto: those windows are shorter than a data symbol and no eligible start occurs. Similarly, the first SM3 stack drains before steady sleep, so zero starts there was a demand-coverage limitation, addressed by the queued-stack challenge. Detailed PASS/FAIL rows are in `phases.csv`.

SBS control transmissions also continue while unavailable: 2, 4 and 19 in the primary SM1/SM2/SM3 windows. The payload-service failure does not depend on whether CP2 permits residual synchronization/control activity.

## Packet attribution: delayed reception versus real leakage

The new trace is immediately before `SpectrumChannel::StartTx`, not at application Send or MAC scheduling (`contrib/nr/model/nr-spectrum-phy.cc:625–630`). Byte tags retain original packet ID across RLC fragmentation/concatenation. Each tagged frame is matched to the receiving UE's existing TB trace by UE and frame-end time; all tagged frames match. `reception-attribution.csv` records successful pre-sleep-only, during-unavailable-only or mixed fragment histories.

**Real leak, packet 76 / UE16, primary SM1:**

- UDP Send accepted at 0.518069160 s, before sleep; `sm1/nr-packets.csv:340`.
- SBS becomes unavailable at 0.520000000 s.
- Its complete 1,200-byte payload starts PHY transmission at **0.520678571 s**, during steady SM1 at configured −20 dBm; `sm1/nr-radio.csv:996`.
- UE TB decodes successfully at 0.520821425 s; UDP reception follows at **0.520921425 s**; `sm1/nr-packets.csv:369`.

This packet was committed before sleep but transmitted over NR afterward. It is not a pre-sleep waveform arriving late. All 1/5/9 primary SM1/SM2/SM3 UDP receptions during unavailable windows have successful radio frames only after sleep entry.

**Legitimate delayed reception, packet 23 / UE3, in-flight SM1 check:** its last successful frame starts at 0.509892855 s and ends at 0.509928567 s, before the 0.510000 s sleep request. UDP reception occurs at **0.510028567 s** afterward. All four successful fragment transmissions are pre-sleep. Seven other receptions in this check mix successful pre-sleep and unavailable-time fragments. Therefore blocking every reception during sleep would discard legitimate packets and merely hide the missing transmission gate.

Exact source rows are indexed in `packet-evidence.json`.

## Packet, delay and modeled energy accounting

| Run | Generated | Accepted sends | On-time received | Overflow | Expiry | Mean delivered delay (ms) | Modeled SBS energy (J) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACTIVE | 318 | 318 | 306 | 0 | 0 | 3.486 | 1.271500 |
| SM1 | 318 | 318 | 306 | 0 | 0 | 3.537 | 1.265867 |
| SM2 | 318 | 318 | 306 | 0 | 0 | 3.723 | 1.253025 |
| SM3 | 318 | 276 | 264 | 42 | 0 | 7.446 | 1.102800 |
| SM3 queued-stack, two cycles | 318 | 241 | 229 | 77 | 0 | 11.527 | 0.908800 |
| SM1 pre-sleep in-flight | 318 | 318 | 306 | 0 | 0 | 3.682 | 1.257933 |

Every run ends with 12 outstanding records; these are not drops. Send failures and late receptions are zero. Generated = delivered + dropped + outstanding in every run. Maximum delivered delay is 29.034 ms for primary SM3 and 33.486 ms for its queued-stack challenge, below the unchanged 50 ms deadline.

Energy is the integral of the existing **modeled** interval-average SBS watts over the 80 ms traffic window, excluding the warm-up and MBS. Independent recalculation verifies every interval power and the unchanged CP2 energy normalization. It is not measured hardware energy. Successful NR payload service during nominal sleep means these modeled savings cannot yet be claimed as validated energy-efficient sleep behavior.

## Cause and proposed fix — not implemented

`nr-training-controller.h:40–46` checks availability only before submitting a new UDP packet. `SetAvailable:48–52` reduces TxPower and toggles that application flag. It does not freeze or purge committed EPC/PDCP/RLC/MAC/PHY work. `NrGnbPhy::SendDataChannels` still updates its PSD and invokes `StartTxDataFrames` (`nr-gnb-phy.cc:1552–1556`), which transmits without consulting the controller. Lower power still permits decoding for these nearby UEs.

Propose a dedicated **SBS user-plane service adapter**, not a scheduler-algorithm change:

1. Disable new SBS user-plane PHY starts at the sleep request and retain that state through deactivation, dwell and waking.
2. Allow frames already started before the boundary to finish and allow their later legitimate UDP receptions.
3. Pause/retain queued SDUs and unsent PHY/HARQ work with immutable ownership/timestamps. Coordinate buffer reports, already-issued grants and HARQ timers; do not silently discard a PacketBurst or simply return from transmission code.
4. Expire held records at the existing deadline and safely retire their associated lower-layer segments/HARQ state.
5. Restore service at exact wake completion and resume only retained unexpired work, without creating a second application send.
6. Explicitly define whether synchronization/control activity remains enabled. This is separate from the required payload-service veto and from the fixed CP2 power model.

There is no demonstrated public lossless pause/resume helper in the current integration. A new adapter needs a bounded one-UE proof followed by these same queued-stack tests. Dedicated bearer teardown or an even lower arbitrary TxPower is not a lossless substitute. Filtering receptions is also not a correct fix.

Acceptance: zero new tagged SBS user-plane PHY starts during every unavailable phase, no successful unavailable-time payload service, preserved pre-sleep completions, correct resumed queues, exact timers/dwell and unchanged formulas/accounting. NR scheduling policy and MCS settings remain untouched. This behavioral work awaits review.

## MBS design and artifacts

`OFFLOADING_DESIGN.md` proposes two pre-associated NR legs per logical UE because this installed module does not support native handover. It describes actual MBS radio delivery, single-leg commit/no duplication, resource-based MBS capacity, residual queues, ownership and wake recovery, and explicitly identifies the abstraction/API limitations. It is a design proposal, not an implemented feature.

Files: per-test simulator logs/errors, command/action/execution records, raw packet/SINR/TB/grant/radio/timeline/mapping/scheduler CSVs; `summary.csv`; `phases.csv`; `analysis.txt`; `packet-evidence.json`; `run.py`; `analyze.py`; `source-before/`; `changes.patch`.

Build passed. All completed runs returned 0 with 81 observations and feasible actions. `analysis.err` is empty and all timing, mask, passive-equivalence, adaptive-MCS, application-gate, tag-attribution, modeled-power and conservation assertions pass. PHY suppression failures are explicitly reported, not converted into test passes.
