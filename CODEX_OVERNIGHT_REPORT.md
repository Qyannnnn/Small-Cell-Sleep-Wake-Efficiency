# CODEX overnight implementation report

## 1. Executive summary

**PASS:** a working 7-input/4-action masked DDQN pipeline executed on live ns-3.40/5G-LENA NR traffic and SINR. The full 1-MBS/7-SBS/140-UE topology completed a single-agent 1,000-step run with **937 optimizer updates**, 59,968 replay samples and a saved checkpoint. Seven independent local DDQNs completed 2,000 steps with **1,937 updates each** on a clearly labeled 14-UE smoke topology. The preserved full-140-UE radio-control baseline reproduced 1,399/1,400 reception and all 140 UEs receiving traffic.

**PARTIAL overall methodology compliance:** all documented reward equations were extracted and implemented, but SINR normalization and numeric references are not fully specified in CP2. Hardware watts are modeled. MBS resource utilization and real offloading are absent. ns3-gym transport compiled but has no completed exchange test. Training runs do not establish convergence or energy/QoS improvement.

**PASS logical-only FedAvg:** two aggregation events executed with changed model parameters. **PARTIAL NR FedAvg:** the attempted NR federation run timed out before step zero and is excluded from successful results.

## 2. Time spent and deadline

- Initial workspace/time verification: **2026-10-12 01:40:36 +08:00**.
- Deadline: **2026-10-12 06:40:36 +08:00** (time-budget file is recorded a few seconds after initial date).
- Report finalization: **2026-10-12T08:02:20.379207+08:00**; approximately **6.36 hours wall time**.
- Formula extraction, audit, corrections and initial compilation: approximately 01:40–01:48 MYT.
- Single-agent, seven-agent, NR baseline and full topology experiments: launched approximately 01:48–01:54; longest successful single-agent process took 432.47 seconds.
- A local TCP permission request remained pending; a subsequent tool observation jumped from approximately 01:54 to 07:57. The approved gym run's configuration is timestamped 07:56. This prolonged permission interval consumed the reporting reserve.
- Final validation/reporting: approximately 07:57–08:02 MYT.

**The five-hour reporting deadline was missed.** This is a task limitation, not a successful timing milestone. No further long experiments were launched after detecting the deadline overrun. Final work was bounded formula/evidence checks, a 200-step validation and reporting.

## 3. Implementation status

| Phase | Status | Executed evidence / limitation |
|---|---|---|
| Workspace and isolation | PASS | pwd matched isolated root; reconfigured original-pointing copied build lock before building |
| DOCX/OMML source extraction | PASS | full XML, paragraph/table extraction and structured equation rendering saved |
| Formula audit | PASS | source paragraphs, alternatives, units, bounds, implementation and missing specifications recorded |
| Seven-input state | PARTIAL | dimension, mode/timers/bounds tested; SINR normalization undocumented; MBS utilization unmeasured |
| Five reward equations | PASS arithmetic / PARTIAL measurement | independent numerical tests and recalculation from actual logs; modeled watts and application ledger |
| ASM/action constraints | PASS | four actions, microsecond timing, dwell and target masks; sleep-to-sleep blocked; capacity not hard-masked |
| Compilation | PASS | isolated optimized NR, gym, training and test targets built |
| Preserved 140-UE NR baseline | PASS | actual radio TxPower control and UDP reception reproduced |
| Live NR single-agent optimizer loop | PASS | 14-UE smoke and full 140-UE runs, losses and parameter changes |
| Seven-agent local DDQN | PASS smoke / PARTIAL full scale | seven agents executed on 14 UEs; full-140-UE seven-agent training not executed |
| FedAvg | PASS logical / PARTIAL NR | weighted numerical test, two logical aggregation events; NR attempt timed out |
| ns3-gym | PARTIAL | source and NR adapter compiled; sandbox TCP initially denied; approved attempt timed out following interface bug; final publication fix compiled, no completed gym exchange |
| Deadline/report reserve | BLOCKED timing objective | permission wait exceeded deadline; delivered reports after deadline |

## 4. Files changed

All project code and evidence is in `scratch/fyp-gym-bridge/` except the small root scratch-build selection below.

- `asm-env-v2.h`: 7D scalar-mode state, configurable state/reference parameters and weights, exact component equations, starting backlog, physical transition duration and completion-event switching cost. Preserved FIFO ownership, modeled offload and FSM.
- `methodology-formulas.h`: shared explicit reward arithmetic and reference validation.
- `ddqn-agent.py`: retained existing online/target networks, masking, replay and correct DDQN/MSE optimizer; reference defaults gamma .95, replay 10,000, target sync 200 optimizer updates.
- `nr-training-controller.h`: real continuous heterogeneous Poisson traffic, ownership ledger and original timestamps, UDP reception/SINR callbacks, queue overflow and deadline expiry, precise radio-power/gating wake event, raw formula evidence, optional gym transport.
- `fyp-nr-train.cc`: reuse existing topology/radio setup; configurable 1/7 SBS and UE counts; explicit serving-SBS attachment; bounded 1ms timeline and single process exchange.
- `fyp-logical-train.cc`: bounded process bridge to existing modeled logical ASM for fast validation.
- `train-ddqn.py`: single/seven local agents, linear epsilon, independent replay, optimizer updates, checkpoint/config/metrics saving, weighted FedAvg, bounded waits and wall time, pipe and optional gym transports, fixed smoke load or `--load 0` for documented per-episode U(.3,2) load draw.
- `test-methodology-formulas.cc`, `test-methodology-environment.cc`, `test-ddqn-methodology.py`, `verify-evidence.py`: focused independent arithmetic, mask/timer, DDQN target, optimizer, weighted aggregation and real-log checks.
- `CMakeLists.txt`: added runners, existing gym target and methodology test.
- `METHODOLOGY_FORMULA_AUDIT.md`, `CODEX_OVERNIGHT_REPORT.md`, `overnight/`: equations, backups, logs, seeds/configurations and checkpoints.
- `scratch/CMakeLists.txt`: optional `FYP_ONLY_SCRATCH` switch bypasses recursive scanning of copied Python environments and unrelated scratch projects; original behavior retained when OFF.

Source backups are in `overnight/source-backup/`. The NR radio-control test source was preserved. Nothing was built or saved into the original project.

## 5. Formula compliance

See `METHODOLOGY_FORMULA_AUDIT.md` for every equation and provenance. Important selected draft alternatives:

- Energy: P761 `clip((Pfull−Pavg)/(Pfull−PSM3),0,1)` including ACTIVE-idle savings.
- Throughput: P770/P771/P773 successfully delivered owned bits / interval / fixed reference; generated or merely transmitted bits excluded.
- Loss: P791 `min(d/max(1,Qstart+A),1)`; overflow+expiry, one terminal outcome per packet.
- Delay: full P802 served delays plus waiting ages divided by `Dmax(Nserved+Nwait)`; empty set=0; no dropped-packet delay; no second normalization.
- Switch: P825 physical mode-change indicator × full transition duration / 5ms; charged once on completion.
- Overall reward: exactly `E+R−3L−D−.2C`; five configurable weights; removed old undocumented energy×(1−loss) term.
- Scalar mode is the explicit user-approved departure from one-hot CP2 encoding.
- CP2 Algorithm 1 has a contradictory feasible-mask `M=0` typo; use its explicit feasibility definition `M=1`.

Numeric choices absent from DOCX remain **engineering parameters**: EMA .1, traffic reference 15 packets/interval, queue 50, Dmax 50ms, throughput 96Mbps, transition watts 11.7 and SINR −10..30dB mapping. Full/idle power interpolation uses a throughput-based utilization proxy rather than measured PRB occupancy. Replay 10,000 follows the user's tonight reference, not the DOCX grid candidate capacities. Target sync uses the user's permitted optimizer-update convention. No grid search executed.

## 6. Compilation and tests

Executed successfully:

```bash
./ns3 configure --disable-examples --disable-tests --out=build --build-profile=optimized -- -DFYP_ONLY_SCRATCH=ON -DNS3_CCACHE=OFF
./ns3 build test-nr-radio-control test-gym-bridge fyp-logical-train fyp-nr-train test-methodology-environment -j 4
g++ -std=c++17 scratch/fyp-gym-bridge/test-methodology-formulas.cc -o scratch/fyp-gym-bridge/overnight/test-methodology-formulas
scratch/fyp-gym-bridge/overnight/test-methodology-formulas
./ns3 run test-methodology-environment --no-build --cwd scratch/fyp-gym-bridge/overnight
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/test-ddqn-methodology.py
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/verify-evidence.py
```

The initial configure encountered unavailable global ccache configuration; isolated build was reconfigured with ccache OFF. Python executable and Torch resolve inside the copied workspace environment; no global/shared environment installation occurred. Final targeted builds and final evidence suite passed. Compiler indentation warnings do not prevent compilation; no runtime result is inferred solely from a successful build.

Logs: `overnight/configure.log`, `build.log`, `build-training.log`, `build-final.log`, `build-final-remaining.log`, `formula-tests.log`, `environment-tests.log`, `ddqn-methodology-tests.log`, `evidence-verification.log`.

## 7. Simulation results

**Preserved NR baseline:** 1 MBS, 7 SBSs, 140 UEs, 3.5GHz, 20MHz. SBS0 ASM request SM2 at 3.5s; actual NR TxPower 23→−20dBm at 3.7s and restored 23dBm at 4.7s. Received 1,399/1,400 packets; 140/140 UEs received traffic. Baseline logs/SINR/pcaps use a fresh `overnight/nr-baseline/` directory.

**NR training:** fixed owner association rather than strongest-RSRP reassociation; heterogeneous continuous exponential interarrival processes (aggregate rate 6000×load×(.7+.1i) packets/s per SBS), 1200-byte packets, 50-packet application admission ledger, 50ms deadline. All successful delivery/throughput and delivered delay come from actual NR UE UDP reception. State retains the last measured downlink SINR; sample counts expose availability/staleness. ASM timers and modeled watts remain separate from dBm.

Full 140-UE single-agent run: 42,106 generated, 6,862 delivered, 34,904 dropped, 340 waiting at terminal observation, 49 late receptions ignored after a prior terminal drop. SBS0 alone delivered 372 packets and produced 2,488 SINR callbacks. These outcomes conserve packets but show **heavy congestion/exploration loss**, not acceptable final QoS or a beneficial learned policy.

## 8. Training evidence

| Run directory under overnight/ | Agents | Episodes | Global control steps | Optimizer updates per agent | Total replay samples | Mean MSE | Process wall time |
|---|---|---|---|---|---|---|---|
| logical-single-seed13 | 1 | 1 | 1000 | 937 | 59968 | 0.140638 | 0.77s |
| nr-single-smoke-seed13 | 1 | 1 | 1000 | 937 | 59968 | 0.122645 | 32.18s |
| nr-single-140ues-seed13 | 1 | 1 | 1000 | 937 | 59968 | 0.060211 | 432.47s |
| nr-seven-smoke-seed13 | 7 | 1 | 2000 | 1937, 1937, 1937, 1937, 1937, 1937, 1937 | 867776 | 0.195100 | 32.71s |
| logical-fedavg-validation-seed13 | 7 | 1 | 200 | 137, 137, 137, 137, 137, 137, 137 | 61376 | 0.147519 | 2.04s |
| nr-final-validation-seed13 | 1 | 1 | 200 | 137 | 8768 | 0.146706 | 0.41s |

Full-140-UE episode reward: **103.450123**; mean MSE **0.060211**; SBS0 online parameter L1 change **235.075958**. Seven-agent smoke rewards: **594.900608, 531.986485, 510.793799, 436.137177, 423.261008, 325.450982, 256.608960**; each agent's parameter changes are recorded in its summary.

Each successful directory contains `config.json` (seed=13, topology and references), `steps.csv` (actions, reward components, epsilon, losses, replay and update counts), simulator logs and `agent-N.pt` (online, target and optimizer states). Representative full checkpoint: `overnight/nr-single-140ues-seed13/agent-0.pt`; multi-agent checkpoints: `overnight/nr-seven-smoke-seed13/agent-0.pt` through `agent-6.pt`. No convergence claim is made.

Failed `nr-gym-single-seed13`, `nr-gym-single-approved-seed13` and `nr-fedavg-smoke-seed13` initial checkpoints have **zero optimizer updates** and are not trained models. Their failed logs are preserved for transparency. The final current-source 1-SBS/2-UE 200-step pipe validation executed 137 updates and is separate from full topology validation.

## 9. FedAvg evidence

`test-ddqn-methodology.py` independently verifies a 3:1 weighted average of models filled with 2 and 10 gives 4. `logical-fedavg-validation-seed13/fedavg.jsonl` records actual aggregation at global steps **100 and 200**, weights from local replay sample counts, and nonzero parameter changes for all seven agents. Seven local replay buffers remain separate; only online parameters aggregate. Target networks follow their configured sync schedule. The coordinator is logical Python process coordination, not simulated MBS parameter-transfer radio traffic. NR federation attempt timed out before observations and has no successful aggregation evidence.

## 10. Limitations and failed attempts

1. Exact state normalization compliance is PARTIAL because CP2 lacks a SINR-normalization equation and several numeric references. MBS free capacity is an explicitly unmeasured constant in no-offload NR training.
2. Real NR serving, SINR, successful reception and end-to-end delay are present. Application admission/backlog/deadline logic is modeled; it includes admitted in-flight packets and is not measured MAC/RLC occupancy. Deadline expiry and overflow are not direct NR PHY drop counters.
3. No real or modeled MBS offload in the NR runner. Existing logical environment offload is modeled only. MBS is always active. Fixed serving association differs from desired highest-RSRP/dynamic redirection behavior.
4. Hardware energy and physical radio shutdown are not measured. NR sleep effect is application gating plus −20dBm TxPower; control/synchronization behavior may persist. ACTIVE load proxy and transition watts need calibration.
5. High offered traffic and exploration caused substantial full-topology loss. Short training proves functioning learning, not convergence or energy-efficient superiority. No baseline comparison or weight search performed.
6. ns3-gym local TCP was initially denied by sandbox. Approved attempt ran after the deadline and failed on an observation-publication defect; that defect was fixed and rebuilt. End-to-end gym is still unverified. Use the verified pipe demo.
7. NR FedAvg attempt timed out before its initial observation because the transport refactor failed to publish the observation; zero steps executed. The publication defect was subsequently corrected and the final pipe runner was tested. Logical FedAvg arithmetic and execution passed, but this does not prove federated NR training.
8. No successful full-140-UE seven-agent/FedAvg training. No automatic resume/evaluation study was implemented tonight.

## 11. Demonstration commands

From the isolated workspace only. The demo creates a unique new output directory and never overwrites the preserved evidence.

```bash
cd /home/saman/ns-allinone-3.40/ns-3.40-codex
pwd
./ns3 configure --disable-examples --disable-tests --out=build --build-profile=optimized -- -DFYP_ONLY_SCRATCH=ON -DNS3_CCACHE=OFF
./ns3 build test-nr-radio-control fyp-nr-train fyp-logical-train test-methodology-environment -j 4

# Quick current-source live NR/DDQN demo: explicitly SMALL, 1 SBS + 2 UEs.
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/train-ddqn.py --backend nr --agents 1 --sbs 1 --ues-per-sbs 2 --steps 200 --timeout 30 --max-wall-seconds 30 --output "scratch/fyp-gym-bridge/overnight/demo-$(date +%Y%m%d-%H%M%S)"

# View the completed full-140-UE training evidence without rerunning it.
cat scratch/fyp-gym-bridge/overnight/nr-single-140ues-seed13/summary.json
head -n 5 scratch/fyp-gym-bridge/overnight/nr-single-140ues-seed13/steps.csv
cat scratch/fyp-gym-bridge/overnight/evidence-verification.log

# Rerun the preserved full NR test; can take several minutes.
FYP_RADIO_DEMO="scratch/fyp-gym-bridge/overnight/radio-demo-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$FYP_RADIO_DEMO"
./ns3 run test-nr-radio-control --no-build --cwd "$FYP_RADIO_DEMO"

# Fast formula/FSM/DDQN/FedAvg checks.
scratch/fyp-gym-bridge/overnight/test-methodology-formulas
./ns3 run test-methodology-environment --no-build --cwd scratch/fyp-gym-bridge/overnight
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/test-ddqn-methodology.py
scratch/fyp-holiday/.venv/bin/python scratch/fyp-gym-bridge/verify-evidence.py
```

For an actual full single-agent rerun, use the trainer with `--sbs 7 --ues-per-sbs 20 --steps 1000 --timeout 300 --max-wall-seconds 1800` and a fresh output directory. For seven local agents use `--agents 7`; add `--fedavg-interval 500` only when ready to validate federation. `--load 0` draws the documented load per episode. Gym remains an experimental option requiring local TCP permission, not the meeting demo.

## 12. Three next priorities

1. Resolve CP2 SINR normalization/reference definitions with the supervisor; measure actual scheduler utilization/MBS capacity and calibrate throughput/power references.
2. Implement and validate MBS traffic redirection with original ownership/timestamps and actual MAC/RLC queue metrics; review offered traffic, buffer size and deadline against required QoS.
3. Finish ns3-gym exchange testing and full-140-UE seven-agent/FedAvg training, then run frozen greedy repeated-seed evaluation against identical baselines. Establish convergence and energy/QoS results separately from pipeline correctness.
