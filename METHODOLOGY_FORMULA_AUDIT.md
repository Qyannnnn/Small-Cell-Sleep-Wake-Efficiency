# CP2 formula audit — progressive record

Source: `../CP2_methodology_reference.docx`; paragraph IDs refer to `overnight/docx-extracted.txt`. Raw OMML preserved in `overnight/document.xml`. Extraction includes table paragraphs. Start 2026-10-12 01:40 MYT; deadline 06:40 MYT.

| Component | Exact DOCX formula (mathematical transcription) | Implemented formula | Source file/function | Normalization | Verification |
|---|---|---|---|---|---|
| Overall state | P654: s_i(t)=[λ_i,B_i,γ_i,m_i,T_i^dwell,T_i^trans,C_MBS^free] | Seven scalars; mode deviation explicitly approved | asm-env-v2.h State | [0,1] | PASS: numerical tests and executed logical/NR evidence |
| Traffic | P661 λ(t)=(1−α_EMA)λ(t−1)+α_EMA A(t); P662 min(λ/λ_max,1) | Same; α=.1 and λ_max=15 configurable engineering references | State/GeneratePoissonArrivals | packets per decision interval / reference packets per interval | PASS equation test; PARTIAL reference values unspecified in DOCX |
| Buffer | P665 B=B_SBS+B_MBS; P666 min(B/B_max,1) | Same owned backlog / qMax | State/OwnedBacklog | packets / packet capacity | PASS: numerical tests and executed logical/NR evidence |
| SINR | P669 P_i h_iu/(N0 B+Σ_(j∈A,j≠i) P_j h_ju) | Existing dB mapping clip((SINR_dB+10)/40,0,1) retained as explicitly labeled engineering approximation | State | DOCX gives NO individual normalization equation or bounds | PARTIAL |
| Mode | P683 one-hot ACTIVE/SM1/SM2/SM3 | 0,1/3,2/3,1 | State | User-approved deviation | PASS: numerical tests and executed logical/NR evidence |
| Dwell | P686 remaining/T_dwell_max; P688 remaining/10ms | Same | State | seconds/0.010 seconds, bounded | PASS: numerical tests and executed logical/NR evidence |
| Transition | P691 remaining/T_trans_max; P692 remaining/5ms | Same | State | seconds/0.005 seconds, bounded | PASS: numerical tests and executed logical/NR evidence |
| MBS free | P695 (C_max−C_used)/C_max; P696 1−ρ_MBS; P698 0≤ρ≤1 | Logical available service capacity fraction initially; actual resource utilization unavailable | MacroCell/State | capacity units / capacity units | PARTIAL modeled capacity |
| Overall reward | P753 w_E E+w_R R−w_L L−w_D D−w_C C | Exactly, weights 1,1,3,1,.2 | Reward | final reward unbounded to [0,1] | PASS: numerical tests and executed logical/NR evidence |
| Energy | P760 (P_max−P_avg)/(P_max−P_min); P761 clip((P_full−P_avg)/(P_full−P_SM3),0,1) | Select P761; include ACTIVE idle savings | RewardComponents | watts / watts | PASS: numerical tests and executed logical/NR evidence |
| Throughput | P770 b_served=b_SBS_served+b_MBSoffload_served; P771 R=b_served/Δt; P773 min(R/R_ref,1) | Select P773; successful bytes converted to bits / seconds / fixed bps reference | RewardComponents | reference throughput unspecified; explicit config required | PASS: numerical tests and executed logical/NR evidence |
| Loss | P782 min(d/max(1,A),1); P789 d=d_overflow+d_expiry; P790 N_available=Q_start+A; P791 min(d/max(1,N_available),1) | Select P791 so old queued packets expiring without arrivals have valid denominator | RewardComponents | dropped packets / available packets | PASS: numerical tests and executed logical/NR evidence |
| Delay | P795 D_p=t_delivery−t_arrival; P796 a_p=t_current−t_arrival; P802 min((Σ_(p∈S)D_p+Σ_(p∈Q)a_p)/(D_max(N_served+N_wait)),1) | Select complete P802; empty set returns 0 as explicit engineering boundary | RewardComponents | seconds / (seconds × packets) | PASS: numerical tests and executed logical/NR evidence |
| Switching | P823 indicator[m(t)≠m(t−1)] τ_trans/τ_max; P825 denominator 5ms; P827 binary alternative | Select duration form P825, one charge in the interval in which physical mode changes, exactly matching the indicator | AdvanceTransition/RewardComponents | seconds/0.005 seconds | PASS: numerical tests and executed logical/NR evidence |
| ASM | P739 P_ACTIVE=P_idle+ρ(P_full−P_idle); Table 4 P713–732: 22.7/11.7/7/1.95/1.10W; 35.5µs/.5ms/5ms transitions; 71µs/1ms/10ms dwell | Preserve exact timers; interval average transition and steady power | UpdatePower/AdvanceTransition | P765 requires interval average; transition power itself unspecified (11.7W modeled assumption) | PARTIAL |
| DDQN | P886 y=r+γ(1−done)Q_target(s′,argmax_(a′∈A′)Q_online(s′,a′)); P888 E[(y−Q_online(s,a))²] | Existing correct selection/evaluation; use MSE | ddqn-agent.py train_step | no normalization | PASS: numerical tests and executed logical/NR evidence |
| FedAvg | P896 θ_global=Σ_i (n_i/Σ_j n_j) θ_i; θ_i←θ_global | PASS: numerical tests and executed logical/NR evidence | pending | sample weights | PASS: numerical tests and executed logical/NR evidence |

## Draft alternatives and missing specifications

P776 served/demand is explicitly tentative and rejected in favor of throughput P773. P803 gives min(D_i/D_max,1), while P802 already includes normalization: do not apply normalization twice. P827 binary switching is an alternative; duration cost follows P825 and the accompanying longer-transition description. P872 mistakenly defines feasible actions with M=0, contradicting P744, P745 and the masked argmax: implement M=1 feasible.

DOCX does not specify numeric α_EMA, λ_max, throughput reference, D_max, buffer size, per-SBS arrival rates, transition watts or SINR normalization. These choices must remain transparent engineering parameters, not claimed exact methodology constants. Units for b_served must match R_ref; use bits and bits/s consistently. No physical hardware energy measurement is available. Logical offloading is not real NR reassociation.

All [0,1] clamps enforce P655/P754. Zero denominators are rejected for configurable references; no-traffic loss uses max(1,N_available), empty delay is 0. Mode remains current physical mode during transitions; only transition target action is feasible.


## Final implementation mapping and provenance

The shared C++ arithmetic in `methodology-formulas.h` is used by **both** `asm-env-v2.h::RewardComponents` (logical model) and `nr-training-controller.h::Observation/GymObservation` (NR observations). The NR runner uses successful UE socket receptions for delivered bits, preserved original admission timestamps for delay, and an ownership ledger spanning unsent and in-flight packets. This ledger is an application model, not an NR MAC/RLC buffer measurement. Real offload bytes are zero: no MBS reassociation exists. Logical environment service and offload are explicitly modeled only.

| Term | Numerator / denominator and units | Reference and clipping | Boundary / provenance in NR |
|---|---|---|---|
| Traffic | raw EMA of arrivals [packets/interval] / λ_max [packets/interval] | λ_max=15; α=.1; clip to [0,1] | Starts 0; no arrivals decays EMA; simulated continuous heterogeneous Poisson arrivals |
| Buffer | owned unsent plus in-flight packet count / 50 packets | clip to [0,1] | Empty=0, full=1; modeled application ledger; no offload queue in NR |
| SINR | physical desired signal/(interference+noise), dimensionless; callback converted to dB | DOCX normalization absent; engineering −10..30dB linear mapping | No sample gives state 0 and metric null; last actual measured sample retained with cumulative sample count; PARTIAL |
| Mode | physical mode index / 3, dimensionless | Explicit user deviation | Current mode retained until exact transition completion; ACTIVE=0; SM3=1; modeled ASM |
| Dwell | remaining seconds / .010 seconds | DOCX common maximum; bounded | ACTIVE and expired dwell=0; timer independent of decision step; modeled ASM |
| Transition | remaining seconds / .005 seconds | DOCX common maximum; bounded | No transition=0; exact fractional timing including 35.5µs; modeled ASM |
| MBS free | (capacity−used)/capacity | Logical model capacity units; NR constant 1 as explicit unavailable scheduler proxy | Zero logical capacity=0; NR no-offload capacity feedback unavailable; PARTIAL |
| Energy | (22.7W−interval average W)/(22.7W−1.1W) | P761 clips 0..1; average integrates transition and steady portions | Full=0; idle savings included; deep=1; watts modeled, never inferred from dBm |
| Throughput | received packet bits / .001s / 96Mbps | P773 reference deliberately fixed, engineering numeric reference | Zero delivery=0; clip max 1; generated or merely sent bits excluded |
| Loss | overflow+expiry drops / max(1,Q_start+arrivals) packets | P791; clip max 1 | Empty=0; old backlog expiry works with no arrivals; late receptions ignored after one drop |
| Delay | delivered delay sum+waiting age sum [seconds] / (.05s × (delivered+waiting packets)) | P802 directly; no second P803 normalization | Empty set returns 0 (explicit boundary convention); expired/dropped packets excluded; original timestamps kept |
| Switching | indicator of **physical mode change** × full transition seconds / .005s | P825; bounded 0..1 | No change=0; once on completion, not each interval; SM1=.0071; SM2=.1; SM3=1 |

The draft uses a tilde on both EMA and normalized traffic notation; implementation keeps a raw EMA and derives its normalized observation separately rather than repeatedly normalizing the recurrence. This interpretation follows the two equations' intended roles and is explicitly disclosed.

## Executed verification

- `overnight/formula-tests.log`: 20 expected-value cases calculated independently of implementation expressions, including a transition average, idle/full energy, delivered throughput, both zero-traffic and backlog-only loss, served+waiting delay and microsecond switching.
- `overnight/environment-tests.log`: 7D state, mode scalars, exact SM1 transition integral, SM3 transition/dwell timers, no capacity-based hard mask, physical completion cost and four-action masks.
- `overnight/ddqn-methodology-tests.log`: online selection versus target evaluation (including a deliberately misleading target argmax), terminal target, exploration/greedy masks, optimizer parameter change, target synchronization and a 3:1 weighted FedAvg arithmetic test.
- `overnight/evidence-verification.log`: executed state/reward/action/packet-accounting checks across logical, NR smoke and full-140-UE training logs. Full NR and seven-agent logs expose denominator, delivered delay sum, waiting age sum, physical switching duration and average watts for independent recalculation.

**Compliance is PARTIAL overall:** source equations are extracted and implemented, but DOCX lacks SINR normalization and several numeric reference definitions; actual MBS utilization/offloading and hardware watts are unavailable. The throughput-reference value does not establish measured maximum NR capacity. No convergence claim is made. Gym transport compiled but timed out before verified exchange; working live NR training evidence uses pipe transport. FedAvg executed twice on logical observations; NR FedAvg attempt timed out before step zero.
