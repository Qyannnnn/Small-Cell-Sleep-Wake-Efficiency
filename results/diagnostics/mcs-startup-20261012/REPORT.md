# Controlled NR startup MCS experiment

**Result:** StartingMcsDl=1 resolves the observed startup starvation for seed 13 during the 200-step window. Delivery rises 4.84×, from 15.55% to 75.29% of generated traffic; all 140 UEs receive UDP packets. Direct grant tracing confirms the suspected 8-byte-versus-10-byte rejection mechanism. Cross-seed generalization and long-run behavior remain untested.

## Configuration and verification

- Both 200-step experiments: 7 SBSs, 20 UEs per SBS, seed 13, load 1.0, 1 ms control steps, ACTIVE (0) throughout. Offered traffic begins at 0.5 s and ends at 0.7 s; no drain period added.
- The single behavioral change is `nrHelper->SetSchedulerAttribute("StartingMcsDl", UintegerValue(1));` in `scratch/fyp-gym-bridge/fyp-nr-train.cc:134`, before `InstallGnbDevice` at line 177.
- Lines 184–190 check each installed scheduler. All eight report StartingMcsDl=1, FixedMcsDl=false and ns3::NrMacSchedulerTdmaRR in `mcs1-seed13-load1/nr-scheduler.csv`. Received TBs subsequently use MCS values 0 through 28, confirming adaptive operation.
- Diagnostic-only `--diagnosticMcs0=1` requires a CSV prefix and overrides the initial MCS for the short control; its scheduler CSV verifies MCS 0 with adaptive operation.
- DDQN, reward components, normalization, action space, sleep/wake logic, traffic generation, 50-record limit and 50 ms deadline are unchanged. The NR scheduler algorithm is unchanged. The library modification only adds a passive trace.

## Full 200-step comparison

| Metric | MCS 0 | MCS 1 |
|---|---:|---:|
| Generated | 8,419 | 8,419 |
| Admitted / accepted UDP sends | 2,588 | 6,663 |
| Send failures | 0 | 0 |
| On-time delivered | 1,309 | 6,339 |
| Delivered / generated | 15.55% | 75.29% |
| Overflow drops | 5,831 | 1,756 |
| Deadline expiries | 937 | 47 |
| Total application drops | 6,768 | 1,803 |
| Late UDP receptions | 57 | 2 |
| Final outstanding | 342 | 277 |
| UEs with zero UDP receptions | 77 | 0 |
| UEs with received TB / SINR samples | 63 | 140 |
| Received TB attempts | 4,871 | 21,911 |
| Corrupt received TBs | 192 (3.94%) | 827 (3.77%) |
| Data SINR samples | 4,871 | 21,911 |
| Sample-weighted SINR p10 / median / p90 | 34.02 / 59.85 / 75.17 dB | 28.11 / 50.40 / 67.43 dB |
| Mean on-time UDP delay | 7.72 ms | 8.35 ms |

Outstanding packets at termination are not drops. Late receptions overlap expiry accounting and are not added to conservation. TB attempts include fragments/retransmissions; they are not UDP packet counts. SINR statistics are sample-weighted across received events, not averages over all UEs. The baseline omits 77 unserved UEs, so the lower pooled SINR after the change does not establish worse radio conditions. Higher absolute corruption count reflects many more received TB attempts; corruption fraction remains similar.

| SBS | MCS 0 on-time | MCS 1 on-time | MCS 0 payload Mb/s | MCS 1 payload Mb/s | MCS 0 zero-Rx UEs | MCS 1 zero-Rx UEs |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 185 | 792 | 8.880 | 38.016 | 10 | 0 |
| 1 | 597 | 716 | 28.656 | 34.368 | 0 | 0 |
| 2 | 137 | 843 | 6.576 | 40.464 | 12 | 0 |
| 3 | 138 | 941 | 6.624 | 45.168 | 12 | 0 |
| 4 | 74 | 855 | 3.552 | 41.040 | 15 | 0 |
| 5 | 103 | 1021 | 4.944 | 49.008 | 13 | 0 |
| 6 | 75 | 1171 | 3.600 | 56.208 | 15 | 0 |

Payload throughput uses on-time UDP receptions × 1,200 bytes × 8 / 0.2 seconds. It is not PHY capacity or the normalized reward component.

## Direct causal check

A separate MCS-0 control ran only 20 steps at the same seed and load with the new grant trace. It exactly matches all 21 original baseline-prefix observations apart from final `done`, validating that tracing preserves behavior.

The trace in `contrib/nr/model/nr-mac-scheduler-tdma.cc:401` records MCS, RBG allocation and TB bytes before the existing `<10` test at line 407. The existing rejection branch zeroes that TB and returns no DCI when all stream TBs are too small (line 424). The condition was observed directly, not just inferred from AMC arithmetic.

| First 20 steps, matched window | MCS 0 control | MCS 1 |
|---|---:|---:|
| Generated | 859 | 859 |
| Delivered on time | 153 | 414 |
| Rejected 8-byte / 53-RBG-unit grants | 1,944 | 3 |

- The MCS-0 control logs the tuple MCS=0, RBG units=53, TB size=8, rejected=true 1,944 times. These are real nonzero allocations discarded below the 10-byte threshold, not zero-resource candidates.
- Of the 77 original no-TB UEs, 76 directly encountered this rejection in the 20-step control. UE95 had four offered packets but no admitted packet in that early window, so it had no candidate grant to observe.
- In MCS 1, all 140 UEs receive their first TB at MCS 1, with the last first-TB reception 17.393 ms after traffic starts. All 77 previously no-TB UEs now receive TBs and UDP packets.
- The original MCS-0 run serves only 63 UEs; the last of those first receives a TB at 189.607 ms.
- MCS 1 logs 584 accepted one-symbol grants of 11 bytes at MCS 1. Subsequent MCS adaptation reaches 28.
- There are still 36 rejected 8-byte grants in the complete MCS-1 run, all for UE34 after adapting to MCS 0. Only three occur in the matched first-20-step window. Thus the change removes the widespread initial-MCS trap, not every later minimum-TB rejection.

This combination of a controlled setting change, directly observed threshold rejection, immediate startup coverage and recovery of the same previously unserved UEs gives strong causal support. It is stronger than an aggregate improvement alone, while still being a single-seed result.

## Remaining limits and next validation

The improvement does not eliminate all losses: 1,756 of the remaining 1,803 drops are overflow, and 47 are expiry. The current 50-record cap still limits admission under load. No changes to it or the deadline are proposed here.

The global admitted-packet-ID destination policy remains unchanged. Because admission improves, its later destination sequence changes as a consequence; total offered counts and arrival streams remain identical. This does not explain away the directly observed bootstrap recovery.

Proposed next step, not run: add paired 200-step MCS-0/MCS-1 experiments at seeds 14 and 15 (four short runs), keeping load 1.0 and all other settings fixed. Combine those with seed 13. Check every UE obtains a first TB and UDP reception, first-TB latency, early 8-byte rejection counts, per-SBS throughput, overflow, expiry and TB corruption. If coverage recovers consistently, retain MCS 1 as the minimal startup setting; investigate residual admission/capacity pressure separately before touching any training formulation.

## Artifacts and execution notes

- Original comparison: `../diagnostics-20261012/A-load1/`, preserved without modification.
- Completed MCS 1: `mcs1-seed13-load1/`, including simulator log, raw CSVs, UE/SBS summaries, per-UE grant summaries and verified scheduler settings.
- Direct control: `mcs0-grant-control-20steps/`, with the same diagnostics.
- `comparison.csv`, `analysis.txt`, `analyze.py` and `run.py` provide results and reproduction. `source-before/` and `changes.patch` provide reviewable backups/diffs.
- Build passed. Both completed runs exited 0 with exactly 201 and 21 protocol observations, respectively, and ACTIVE throughout. CSV totals match `@FYP`, and every UE has the intended serving gNB and CONNECTED_NORMALLY state.
- The first MCS-1 attempt hit a 300-second wall-time cap after step 155. It is preserved in `mcs1-incomplete-wall-timeout/` and excluded from final results. The successful repeat uses the same 200 steps with a 900-second wall allowance; all 156 incomplete-attempt snapshots reproduce exactly. Completed wall durations: MCS 1 615.65 s; MCS-0 control 77.57 s. No full-length training was run.
- All reads/writes for this experiment were within the codex workspace. The original ns-3.40 directory was not modified. No further behavioral changes were applied.
