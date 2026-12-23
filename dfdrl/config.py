"""Experiment settings: the simulated network and the training schedule.

Every value of the final experiment is defined here once, so training, testing and the baseline always use the same
network. The comment next to each value says where it comes from (report Table 3.2 / Section 3.3):
    [2]  Amine 2022, [6] Salem 2018, [22] Amine 2020, [23] Fall 2024, [40] Pan 2025 (report reference numbers),
    "calibrated" = chosen in a calibration run whose folder is named, "design" = our own design choice.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]          # scratch/fyp-gym-bridge
NS3_ROOT = PROJECT.parents[1]                          # ns-3.40


# ---- the simulated 5G network ----
# NetworkConfig turns these values into the command-line flags of the ns-3 program (fyp-nr-train). Only values that
# differ from the simulator's own defaults are passed, exactly as the earlier scripts did.

@dataclass(frozen=True)
class NetworkConfig:
    name: str
    sbs: int = 5                          # five SBSs on a 100 m ring around the MBS (supervisor topology)
    ue_positions: str = ''                # fixed user layout CSV (layouts/), the same in every episode
    ue_traffic_ref: float = 40            # users at which an SBS offers the reference load (traffic grows with users)
    antenna_side: int = 1                 # 1 x 1 antennas (SISO) [2]; 4 x 4 gave unrealistic SINR (calibrated)
    indoor_share: float = 1.0             # all users indoor, 3GPP TR 38.901 outdoor-to-indoor loss (calibrated)
    o2i_low_loss_share: float = 1.0       # low-loss building walls (3GPP TR 38.901)
    traffic_ref: float = 5                # lambda_max for the traffic state: p99 arrivals per SBS per ms at load 1
    r_ref_mbps: float = 26                # R_ref: saturated SBS throughput (power model and throughput reward)
    sinr_min_db: float = 10               # state SINR scale: (dB - min) / (max - min), clipped to 0-1
    sinr_max_db: float = 40
    mbs_tx_power_dbm: float = 43          # MBS 43 dBm [23]; SBS 23 dBm [23] is the simulator default
    mbs_packets_per_step: int = 2         # MBS offload budget per ms, shared by all SBSs (calibrated, v17)
    mbs_capacity: int = 20                # MBS admission queue for offloaded packets (calibrated, v17)
    steps: int = 128                      # decision steps of 1 ms per episode
    packet_size_bytes: int = 1200         # CP2 B_pkt, size of every application packet (v22b: 1500 as [29])
    qos_penalty: float = 0.0              # reward: extra penalty per step while the SBS's recent drop rate is above
                                          # the 5% QoS limit (reward.py; Huang et al. 2026 threshold penalty); part of
                                          # the MDP, so training and testing always use the same value

    def simulator_flags(self, seed, load, sbs_loads=None):
        """Flags of one simulator run (one episode)."""
        flags = [f'--numSbs={self.sbs}', '--uesPerSbs=2', f'--steps={self.steps}', f'--seed={seed}', f'--load={load}']
        if self.ue_positions:
            flags += [f'--uePositions={(PROJECT / self.ue_positions).resolve()}',
                      f'--ueTrafficRef={self.ue_traffic_ref}', '--attachSeconds=1.0']
        if self.indoor_share:
            flags += [f'--indoorShare={self.indoor_share}', f'--o2iLowLossShare={self.o2i_low_loss_share}']
        if self.antenna_side != 4:
            flags.append(f'--antennaSide={self.antenna_side}')
        for key, value, default in [('trafficRef', self.traffic_ref, 15), ('rRefMbps', self.r_ref_mbps, 75),
                                    ('sinrMinDb', self.sinr_min_db, 40), ('sinrMaxDb', self.sinr_max_db, 80)]:
            if value != default:
                flags.append(f'--{key}={value}')
        if self.mbs_tx_power_dbm != 23:
            flags.append(f'--mbsTxPowerDbm={self.mbs_tx_power_dbm:g}')
        if self.mbs_packets_per_step != 10:
            flags.append(f'--mbsPacketsPerStep={self.mbs_packets_per_step}')
        if self.mbs_capacity != 100:
            flags.append(f'--mbsCapacity={self.mbs_capacity}')
        if self.packet_size_bytes != 1200:
            flags.append(f'--packetSizeBytes={self.packet_size_bytes}')
        if sbs_loads is not None:
            flags.append('--sbsLoads=' + ','.join(str(x) for x in sbs_loads))
        flags.append('--mbsOffload=1')
        return flags


# v21: the network of the November results (42 users, 10/10/10/7/5). Kept so the new code can be checked against
# the old scripts step by step (tests/check_equivalence.py).
V21 = NetworkConfig(name='v21', ue_positions='layouts/v21-ue-positions-50m.csv', ue_traffic_ref=40, r_ref_mbps=26)

# v22: the final network (user design, 24 Nov 2026): 1 MBS, 5 SBSs, 10 users on every SBS (50 users,
# layouts/make-v22-layout.py). All values below from results/calibration-v22-10x5_20261124-1243:
#   (1200-byte values, superseded below) ue_traffic_ref 56 : the smallest traffic cut for which Always ACTIVE loses < 3% at load 1.0 on all 5 seeds
#                       (40: up to 5.2%, 48: up to 4.6%, 56: 2.1-2.8%); each user then requests about 1.05 Mbit/s at
#                       load 1.0 (offered_rate.txt), close to the user rate requirement R_min = 1 Mbit/s in [2]
#   traffic_ref 4     : p99 of new packets per SBS per ms at load 1.0 (summary-r56.txt), as up to v21
#   r_ref_mbps 19.3   : saturated SBS throughput on this network (summary.txt, sat-r5; x2 overload gives 19.1)
#   SINR scale 10-40  : unchanged; state SINR p1 10.9 / p99 37.1 dB (summary-r56.txt)
#   qos_penalty 0     : the reward of v21 (no QoS penalty). 25 Nov 2026 the user chose the v21 design (training loads
#                       U(0.3, 2.0), v21 reward and grid settings) over a QoS-penalty reward with U(0.1, 1.0); the
#                       penalty stays available in reward.py (see Future Work)
#   packet 1500 B     : 25 Nov 2026 (user): [29] Razzac 2023 "Packet size 1500 bytes". Re-calibrated for it
#                       (results/calibration-v22-1500B_20261125-1340): traffic reference 75 -> 0.99 Mbit/s per user at
#                       load 1.0 ([2] R_min = 1 Mbit/s), Always ACTIVE drop 1.8-3.2% at load 1.0 on 5 seeds (mean 2.3%);
#                       lambda_max p99 = 4; R_ref = 18.4 Mbit/s (saturated, 5 seeds). The rebuilt simulator reproduces
#                       the 1200-byte network packet for packet (analysis.txt).
V22 = NetworkConfig(name='v22', ue_positions='layouts/v22-ue-positions-10x5.csv', ue_traffic_ref=75, traffic_ref=4,
                    r_ref_mbps=18.4, packet_size_bytes=1500, qos_penalty=0.0)

NETWORKS = {'v21': V21, 'v22': V22}


# ---- reward ----
# Five terms per SBS and step (report Section 3.4.3): energy saved, throughput, packet loss, delay, switching.
# Weights w_E, w_R, w_L, w_D, w_C are the same for every agent (fair comparison); packet loss has the largest weight
# because the 5% drop limit is the main QoS requirement.

REWARD_WEIGHTS = (1.0, 2.0, 3.0, 2.0, 0.2)
LEARN_REWARD_SCALE = 0.0025       # agents learn from reward / 400 (the real-unit reward is about x400 the CP2 size)


# ---- training schedule ----

@dataclass
class TrainConfig:
    algo: str = 'ddqn'                         # ddqn, ppo or qlearning
    federated: bool = True                     # False = independent agents (no FedAvg)
    seed: int = 13
    episodes: int = 1000                       # supervisor, 24 Nov 2026 (was 600)
    load_low: float = 0.3                      # each training episode draws its load from U(low, high): 0.3-2.0 as in
    load_high: float = 2.0                     # v21, inside the 0.1-2.0 range planned in CP1. U(0.1, 1.0) was tried in
                                               # grid-v22_20261124-1417: every PPO run collapsed to always-SM3
    fedavg_interval: int = 2000                # cumulative training steps between FedAvg rounds
    fed_same_init: bool = True                 # every federated agent starts from the same model (standard FedAvg)
    epsilon_horizon: int = 40000               # steps over which epsilon falls from 1 to 0.05 (DDQN, Q-learning)
    warmup_active_episodes: int = 20           # first episodes all ACTIVE (DDQN, Q-learning); learning still happens
    explore_active_prob: float = 0.5           # share of random actions that are ACTIVE (PPO: initial ACTIVE prob.)
    weights: tuple = REWARD_WEIGHTS
    learn_reward_scale: float = LEARN_REWARD_SCALE
    checkpoint_every: int = 50                 # keep a model every N episodes (for the checkpoint choice)
    resume_every: int = 10                     # crash-safe resume point every N episodes
    log_transitions: bool = True               # transitions.jsonl: every raw step, for verify-evidence.py
    hyper: dict = field(default_factory=dict)  # agent hyperparameters (agents/__init__.py make_agent)

    def as_dict(self):
        return asdict(self)
