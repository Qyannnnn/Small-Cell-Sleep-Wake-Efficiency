# NR packet-delivery diagnostics — 2026-10-12

Two runs completed: 7 SBSs, 20 UEs per SBS, seed 13, 200 steps, all actions ACTIVE (0). A: load 1.0; B: load 0.1. Traffic window: simulation time 0.5–0.7 seconds. No extra drain period. No behavioral fixes implemented.

## Main finding

The leading cause is an MCS-0/TDMA startup scheduling trap under simultaneous load, amplified by the 50-record admission cap. This is strongly supported by the source and the diagnostic results; rejected scheduler grants were not directly traced, so the complete causal path remains an inference. Lower load restores UDP reception to every UE.

## Comparison

| Metric | A: load 1.0 | B: load 0.1 |
|---|---:|---:|
| Generated | 8,419 | 859 |
| Admitted / accepted UDP sends | 2,588 | 859 |
| Send failures | 0 | 0 |
| Overflow drops | 5,831 | 0 |
| Deadline expiries | 937 | 0 |
| On-time UDP receptions | 1,309 (15.55% of generated) | 841 (97.90%) |
| Late UDP receptions | 57 | 0 |
| Final outstanding records | 342 | 18 |
| UEs with zero UDP receptions | 77 / 140 | 0 / 140 |
| Received TB attempts / corrupt | 4,871 / 192 (3.94%) | 1,720 / 6 (0.35%) |
| Mean on-time delay | 7.72 ms | 3.10 ms |
| Maximum on-time delay | 49.84 ms | 8.15 ms |

Late receptions overlap expiry accounting and must not be added to generated-packet conservation. Of A’s 57 late receptions, 55 were ignored after ledger expiry and 2 caused expiry while still tracked. The 18 outstanding records in B are stop-boundary observations, not drops. TB attempts include retransmissions/fragments and are not one-to-one with UDP packets.

| SBS | A generated | A on-time | A overflow | A expiry | A zero-Rx UEs | B generated | B on-time | B waiting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 811 | 185 | 438 | 138 | 10 | 83 | 83 | 0 |
| 1 | 981 | 597 | 282 | 59 | 0 | 103 | 100 | 3 |
| 2 | 1058 | 137 | 721 | 150 | 12 | 93 | 90 | 3 |
| 3 | 1214 | 138 | 878 | 148 | 12 | 128 | 125 | 3 |
| 4 | 1300 | 74 | 1028 | 149 | 15 | 142 | 140 | 2 |
| 5 | 1413 | 103 | 1116 | 144 | 13 | 143 | 139 | 4 |
| 6 | 1642 | 75 | 1368 | 149 | 15 | 167 | 164 | 3 |

## Source evidence and causal mechanism

1. `contrib/nr/helper/nr-helper.cc:70` selects `NrMacSchedulerTdmaRR` by default. `contrib/nr/model/nr-mac-scheduler-ns3.cc:124` defaults `StartingMcsDl` to 0; line 535 initializes each UE with it.
2. `contrib/nr/model/nr-mac-scheduler-tdma.cc:147` sorts by scheduler weights and lines 231–240 distribute one full-band symbol at a time. `contrib/nr/model/nr-mac-scheduler-ue-info-rr.h:54` compares only current allocation, while `nr-mac-scheduler-ns3.cc:1559` and `nr-mac-scheduler-ue-info.cc:130` reset allocation after scheduling. This provides no persistent cross-slot service-age priority.
3. `contrib/nr/model/nr-mac-scheduler-tdma.cc:395` clears TBs smaller than 10 bytes; lines 412–416 return no DCI when all TBs are below the threshold.
4. The standalone AMC calculation in `check-amc.cc` (no simulation or random draws) confirms that MCS 0, 53 RBs and one symbol produce an 8-byte TB. Two symbols produce 20 bytes. MCS 1 produces 11 bytes with one symbol. See `amc.csv`.
5. `contrib/nr/model/nr-ue-phy.cc:1209` emits data SINR/CQI during enabled reception. A UE receiving no useful data grant cannot bootstrap its normal data CQI feedback. A’s 63 UEs with TB reception all began at MCS 0 with at least two symbols; the other 77 had no received TBs or SINR callbacks despite admitted/accepted UDP sends. In B all 140 UEs received initial TBs with at least two symbols and all received UDP packets.
6. A persistent population of stalled UEs occupies application records until expiry, causing overflow in `scratch/fyp-gym-bridge/nr-training-controller.h:67`; expiry is at line 74. Thus 86.16% of A’s reported drops were never transmitted. The cap and deadline remain 50 records and 50 ms.

This pattern is more consistent with lack of useful scheduled service than widespread decoding loss. SBS3, SBS5 and SBS6 recorded zero corrupted received TBs in A, yet their on-time UDP delivery was poor. Accepted UDP send does not prove an actual gNB transmission; this instrumentation does not directly observe EPC/RLC enqueue or rejected DCIs. Those are remaining limits, not evidence of a broken attachment.

## UE setup, SINR and traffic distribution

All 140 bind/connect calls succeeded. All UEs finished CONNECTED_NORMALLY (RRC state 9) with the intended serving gNB and unique UE IPs. Device cell IDs are 3,5,7,9,11,13,15; the corresponding single-BWP/RRC cell IDs are 4,6,8,10,12,14,16. This offset is intentional: `nr-helper.cc:870` assigns a device cell ID, line 890 separately assigns the BWP cell ID, and `nr-helper.cc:1103` connects NAS using `GetBwpId`. Do not treat the offset as a mapping failure.

Zero UDP-reception UE indices in A:
- SBS0: 0, 1, 5, 7, 9, 11, 14, 15, 17, 19
- SBS1: none
- SBS2: 41, 43, 44, 46, 48, 52, 53, 55, 56, 57, 58, 59
- SBS3: 60, 61, 63, 64, 66, 68, 69, 70, 73, 77, 78, 79
- SBS4: 81, 82, 83, 84, 85, 87, 88, 89, 92, 93, 94, 95, 97, 98, 99
- SBS5: 100, 105, 107, 108, 110, 111, 113, 114, 115, 116, 117, 118, 119
- SBS6: 120, 121, 122, 123, 124, 126, 127, 129, 130, 131, 133, 134, 136, 138, 139

UE12 additionally had zero on-time reception but two late receptions. Its SINR median was 62.86 dB with no TB corruption; high SINR alone did not ensure timely UDP delivery.

The existing SBS SINR still retains the latest positive callback (`nr-training-controller.h:140–143`), unchanged for training compatibility. In A, 77 UEs have no SINR observations; displayed SBS SINR describes served UEs and conceals the unserved population. Final SBS3/5/6 samples were approximately 9.93/11.43/11.93 ms old. At low load, some per-UE samples were 183.89 ms old because traffic was sparse; age alone is not a failure indicator. Per-UE summary CSVs include counts, min/p10/median/p90/max and sample age. Raw CSVs retain cell, RNTI and timestamps.

Global packet-ID selection (`nr-training-controller.h:66–68`) causes unequal per-cell counts: A’s per-UE admitted ranges are 10–33, 27–45, 10–24, 13–24, 6–19, 7–21, 7–18. All 140 UEs received admitted traffic, including every zero-reception UE. It is therefore not the primary explanation for zero service. The policy remains cross-cell coupled; overflow does not consume an ID. Overflow diagnostic UE values denote the candidate destination, not a transmitted packet. Short Poisson runs also naturally have unequal counts.

## Smallest proposed corrective change — not applied

After review, test one simulation-level line before installing devices:

```cpp
nrHelper->SetSchedulerAttribute("StartingMcsDl", UintegerValue(1));
```

This is the lowest startup MCS that the current AMC accepts for a single-symbol 53-RB grant (11 bytes versus the 10-byte minimum). Keep adaptive MCS enabled, retain TDMA RR, and leave the controller, queue/deadline, DDQN and normalization untouched. This is a targeted bootstrap workaround, not a guarantee of cross-slot scheduler fairness or capacity at load 1. Repeat A for 200 steps after approval; success means every UE obtains data SINR/TB service and sharply reduced expiry/overflow. If starvation remains, trace rejected scheduler grants and consider enforcing a minimum valid bootstrap allocation or persistent scheduler fairness.

## Artifacts and verification

- `A-load1/` and `B-load0.1/`: simulator logs/errors, commands, execution times, packet events, raw SINR/TB observations, mapping, SBS and UE summaries.
- `run-experiments.py`: reproducible two-run harness; feeds exactly 200 rows of seven zeros.
- `analyze.py`: CSV summaries and conservation/setup checks; filters PHY observations to the traffic window.
- `analysis.txt`: complete analysis output.
- `source-before/`: backup of both modified pre-instrumentation sources.
- Build passed. Both runs exited 0 with 201 protocol observations and ACTIVE throughout. Per-SBS and total CSV accounting matches `@FYP`.
- All 201 A protocol snapshots match the original seed-13 baseline prefix exactly, apart from the final `done` value for the shorter run. This validates unchanged simulated behavior for the principal experiment.
- Diagnostic collection is opt-in using `--diagnosticsPrefix=<existing-directory>/nr`; empty/default leaves it disabled. No reward, algorithm, normalization, action-space or sleep/wake changes were made. All writes were inside `ns-3.40-codex`; the original workspace was untouched.
