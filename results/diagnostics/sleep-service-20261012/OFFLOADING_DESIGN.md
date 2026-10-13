# Proposed actual NR MBS offloading — design only

No offloading or sleep-service behavioral fix has been implemented. The sleep tests fail actual user-plane suppression, so that adapter must be corrected and accepted before integrating this design. StartingMcsDl=1, adaptive MCS and the native scheduler algorithm remain unchanged.

## Recommended construction: two pre-associated NR legs per logical UE

The installed NR documentation states that handover is unsupported (`contrib/nr/doc/source/nr-module.rst:2229`), and `NrHelper` has no LTE-style HandoverRequest API. Its construction code also notes that handover is not working (`contrib/nr/helper/nr-helper.cc:888`). AddX2Interface and common LTE RRC classes do not establish working NR handover. Repeated AttachToEnb during sleep/wake is not a supported substitute for context/bearer/HARQ transfer.

For a small FYP implementation focused on sleep scheduling, propose a **fixed, pre-associated two-leg downlink service abstraction**:

- Keep each existing physical UE Node, position, immutable home SBS and logical UE identity.
- Install its current SBS NR UE device plus a second NR UE device associated with the always-active MBS. Each has its own IMSI, RRC/NAS context and IP address; both terminate on the same UE Node/application.
- Attach both devices once during initialization and complete warm-up before controlled traffic. Keep the existing frequency, bandwidth, numerology, power, packet size, arrival process and receiver port unless a separately reviewed model change is required.
- The remote host owns one sender socket per destination leg. SBS-available packets use the SBS-leg IP. Eligible offloads use the MBS-leg IP. The EPC forwards each IP through that device's bearer to its serving gNB, so MBS delivery traverses the actual MBS NR MAC/PHY/channel rather than a logical counter or ideal link.
- Maintain explicit device/IMSI/IP-to-logical-UE, home-SBS and serving-leg maps. Do not infer ownership from a flattened two-device index. Keep SBS-leg SINR and MBS-leg link observations separate rather than silently replacing the CP2 SBS SINR with an MBS sample.
- Bind receiver sockets to the two local UE IPs on the same UDP port and feed both callbacks into one ownership ledger. Distinct bound callbacks identify the receiving leg. Count delivery only at successful UE UDP reception, and cross-check the MBS PHY/serving-cell traces.

Existing building blocks support this construction path: NrHelper::InstallUeDevice creates a per-device RRC, NAS, IMSI and adds the device to its Node (`nr-helper.cc:675–739`). EPC bearer activation resolves IP by GetInterfaceForDevice (`src/lte/helper/no-backhaul-epc-helper.cc:485`). This is source-supported construction, **not yet demonstrated multi-device EPC integration**. First validate one logical UE with two devices before scaling.

This requires explicit review of the radio-model abstraction. It is not native single-modem handover, standardized dual connectivity or PDCP splitting. At 140 logical UEs it creates 280 NR UE devices/contexts. Both legs consume control/SRS resources even when one is idle. MultiModelSpectrumChannel skips propagation between devices on the same Node (`src/spectrum/model/multi-model-spectrum-channel.cc:298`), so self-interference is not modeled. UE uplink application traffic is outside the present CP2 scope; multihomed IP routing would need additional review if introduced later. All research baselines must use the same two-leg topology if this abstraction is approved.

If a strict single-NR-modem model is mandatory, the current module lacks the required runtime handover feature. That requires a separate NR feature implementation or a supported-version migration and should not be disguised as an application routing tweak.

## One record, one transmission leg, no duplication

Use a central environment record with immutable packet ID, home SBS, logical UE, original arrival time and deadline. Maintain explicit states instead of the current single sent flag:

1. Local unsent: eligible for SBS transmission when available or MBS admission when SBS unavailable.
2. SBS committed/in flight: already accepted for the SBS transport/bearer; never also send it through MBS.
3. MBS committed/in flight: accepted for MBS service; retain that leg across a later SBS wake.
4. Delivered or expired: one terminal accounting outcome.

Maintain per-origin FIFO lists of local unsent packets and an origin-preserving shared MBS admission cursor. A fixed round-robin rule grants residual MBS resources across requesting SBSs; this is an application offload admission rule, not a change to the NR scheduler.

For an offload, reserve a share of the single MBS budget, submit the original packet to its MBS-leg socket, then atomically mark its leg committed if Send succeeds. If Send fails, release the reservation and leave the record unsent; do not count that as successful delivery. Do not manufacture a second packet identity or reset its age. Never resend a committed record through the other leg merely because its reception is delayed.

Packets already committed to the SBS when sleep begins remain SBS-owned and held by the validated lower-layer pause adapter. Do not try to extract an in-flight UDP/IP packet by copying it into MBS service: that creates duplication risk. This conservative design leaves them for SBS wake or deadline expiry; new/unsent records are offload candidates.

Default EPS bearers are sufficient to establish the first proof. Optional ActivateDedicatedEpsBearer + EpcTft filters can isolate flows for accounting, but a TFT selects a bearer, not a different serving gNB. DeActivateDedicatedEpsBearer does not provide lossless pause/resume or queue transfer, and default bearer ID 1 cannot be deactivated through it (`nr-helper.cc:1161`).

## Measure MBS capacity from radio resources

Retain the exact CP2 state equation: C_free = (C_max−C_used)/C_max = 1−rho_MBS.

Define both C_max and C_used in consistent RB-symbol resource units over the existing 1 ms interval. C_max comes from runtime MBS RB count, symbols per slot and configured slot timing. C_used is the union of occupied or unavailable/reserved RB-symbols, including data, retransmissions and necessary control/SRS reservations. Count the shared MBS once, not once per requesting SBS. Do not use UDP delivery / 96 Mb/s as MBS utilization.

Useful existing traces/APIs:

| API/trace | Purpose and limit |
|---|---|
| NrHelper::GetGnbPhy(mbsDevice,0), GetRbNum(), GetSymbolsPerSlot() | Configured resource grid |
| NrGnbPhy SlotDataStats and SlotCtrlStats | Per-slot resource use; implemented at `nr-gnb-phy.cc:895–969` |
| NrGnbPhy RBDataStats | Cross-check occupied RB maps per symbol |
| NrGnbMac DlScheduling / UlScheduling | Direction, symbol start/count, UE, MCS, TB bytes, NDI/RV/HARQ ID (`nr-gnb-mac.cc:1235–1252`, `nr-phy-mac-common.h:663`) |
| RxPacketTraceUe and UDP receiver | Decode outcomes versus actual completed application delivery |
| Passive allocation-detail observer if needed | Resolve reservations not represented fully by existing statistics; no scheduler policy modification |

SlotDataStats alone mixes directions and does not justify an unqualified DL capacity estimate. Validate resource union, direction and control/SRS accounting against the configured TDD/flexible grid. CP2 requires an agreed utilization definition; this proposed full-grid resource definition must be approved before replacing the placeholder.

Available resource fraction is not a guaranteed packet count. Admission needs a bounded estimate of resource cost per packet from measured MBS payload/resource efficiency or its AMC/MCS observations. Carry reservations for committed traffic until actual allocation or terminal expiry so successive steps do not repeatedly overbook free capacity. Use the same single shared budget for all SBS proposals. Allow packet reservations to span multiple control intervals within the remaining deadline: requiring an entire 1,200-byte SDU to fit in one 1 ms grant can block initial fragmented service. Keep retrospective utilization reporting separate from prospective reservations so an allocation is not subtracted twice. The native NR scheduler still determines actual service; reception, delay and loss remain measured. Initial cost-estimation policy and treatment of reservation prediction errors need a small capacity-saturation acceptance test, not NR scheduler optimization.

## Overflow, residuals, ownership and wake recovery

- Preserve the existing 50-record per-owner limit. Local unsent, SBS committed and MBS committed records share that limit; do not create a second independent 50-packet allowance at the MBS.
- Preserve the 50 ms deadline from original generation. Offload and queue movement never reset it.
- If MBS cannot reserve capacity, retain the original record in the home SBS's local unsent FIFO. It remains an observable residual, eligible for SBS service at exact wake completion.
- An accepted MBS record remains with MBS after wake, consistent with sticky successfully offloaded packets. The SBS recovers local residuals, not a duplicate of MBS-committed work.
- Count overflow at admission and expiry once, attributed to the home SBS regardless of eventual service leg. Late arrivals after expiry stay late; duplicate receptions receive no second credit.
- Attribute actual SBS/MBS delivered bits and delay to the immutable home SBS for the existing CP2 throughput and delay equations.
- Expose local-unsent, SBS-in-flight and MBS-in-flight counts separately. Keep current owned-record admission semantics until the CP2 queue-observation contract is finalized; do not silently equate that ledger with MAC/RLC occupancy.
- The service adapter must safely remove expired held SDUs/segments and resolve their HARQ state before resuming. The current application expiry only deletes a tracking record and cannot purge lower-layer work.

## Proposed stages after review

1. Fix and repeat the present sleep-service tests: no new SBS user-plane PHY starts while unavailable; valid pre-sleep transmissions may still complete reception afterward; retained packets resume without duplication.
2. One logical UE, two pre-associated devices: alternate which destination IP is used; prove MBS/SBS PHY and UDP leg attribution, original identity and unchanged packet bytes.
3. One SBS, its UEs and MBS: controlled sleep/wake with real MBS delivery, resource feedback and local residual recovery under bounded MBS admission.
4. Two SBSs sharing MBS: test shared budget, per-origin fairness, saturation, deadline and wake behavior.
5. Seven SBSs/140 logical UEs: short environment acceptance, then DDQN/FedAvg only after that passes.

No stage changes CP2 reward formulas, DDQN logic or NR scheduling policy. No offloading code has been written during this validation.
