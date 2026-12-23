"""Experiment settings: the simulated network, the reward weights and the training schedule.

Every value is defined here once, so training, testing and the baseline always use the same settings.
"""
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]          # scratch/fyp-gym-bridge
NS3_ROOT = PROJECT.parents[1]                          # ns-3.40


# =====================================================================================================================
# 1. NETWORK - the simulated 5G network (report Section 3.3)
# =====================================================================================================================
# NetworkConfig turns these values into the command-line flags of the ns-3 program (fyp-nr-train).
# Only values that differ from the simulator's own defaults are passed.

@dataclass(frozen=True)
class NetworkConfig:
    name: str
    sbs: int = 5                          # five SBSs on a 100 m ring around the MBS
    ue_positions: str = ''                # fixed user layout CSV (layouts/), the same in every episode
    ue_traffic_ref: float = 40            # users at which an SBS offers the reference load
    antenna_side: int = 1                 # 1 x 1 antennas (SISO) [2]
    indoor_share: float = 1.0             # all users indoor, 3GPP TR 38.901 outdoor-to-indoor loss
    o2i_low_loss_share: float = 1.0       # low-loss building walls (3GPP TR 38.901)
    traffic_ref: float = 5                # lambda_max of the traffic state: p99 arrivals per SBS per ms at load 1
    r_ref_mbps: float = 26                # R_ref: saturated SBS throughput (power model and throughput reward)
    sinr_min_db: float = 10               # SINR state scale: (dB - min) / (max - min), clipped to 0-1
    sinr_max_db: float = 40
    mbs_tx_power_dbm: float = 43          # MBS 43 dBm [23]; SBS 23 dBm [23] is the simulator default
    mbs_packets_per_step: int = 2         # MBS offloading rate per ms, shared by all SBSs (calibrated)
    mbs_capacity: int = 20                # MBS queue limit for offloaded packets (calibrated)
    steps: int = 128                      # decision steps of 1 ms per episode
    packet_size_bytes: int = 1200         # B_pkt, size of every packet
    qos_penalty: float = 0.0              # optional extra penalty while the drop rate is above 5% (not used: 0)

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


# v21: an earlier network version, kept only for the import check (tests/check_imports.py).
V21 = NetworkConfig(name='v21', ue_positions='layouts/v21-ue-positions-50m.csv', ue_traffic_ref=40, r_ref_mbps=26)

# v22: the final network - 1 MBS, 5 SBSs, 10 indoor users per SBS, 1500-byte packets [29].
# Calibrated values (Appendix A, final-results/calibration/):
#   ue_traffic_ref 75 : each user requests about 1 Mbit/s at load 1.0 (R_min = 1 Mbit/s [2])
#   traffic_ref 4     : 99% of steps have at most 4 new packets per SBS at load 1.0
#   r_ref_mbps 18.4   : saturated SBS throughput (mean of 5 seeds)
V22 = NetworkConfig(name='v22', ue_positions='layouts/v22-ue-positions-10x5.csv', ue_traffic_ref=75, traffic_ref=4,
                    r_ref_mbps=18.4, packet_size_bytes=1500, qos_penalty=0.0)

NETWORKS = {'v21': V21, 'v22': V22}


# =====================================================================================================================
# 2. REWARD - weights of the five reward terms (report Section 3.4.3)
# =====================================================================================================================
# Energy saved, throughput, packet loss, delay, switching. The same weights for every agent (fair comparison).

REWARD_WEIGHTS = (1.0, 2.0, 3.0, 2.0, 0.2)
LEARN_REWARD_SCALE = 0.0025       # agents learn from reward / 400


# =====================================================================================================================
# 3. TRAINING - the training schedule (report Section 3.6)
# =====================================================================================================================

@dataclass
class TrainConfig:
    algo: str = 'ddqn'                         # ddqn, ppo or qlearning
    federated: bool = True                     # False = independent agents (no FedAvg)
    seed: int = 13
    episodes: int = 1000
    load_low: float = 0.3                      # each training episode draws its load from U(low, high)
    load_high: float = 2.0
    fedavg_interval: int = 2000                # training steps between FedAvg rounds
    fed_same_init: bool = True                 # every federated agent starts from the same model
    epsilon_horizon: int = 40000               # steps over which epsilon falls from 1 to 0.05 (DDQN, Q-learning)
    warmup_active_episodes: int = 20           # first episodes all ACTIVE (DDQN, Q-learning)
    explore_active_prob: float = 0.5           # share of random actions that are ACTIVE (PPO: initial ACTIVE prob.)
    weights: tuple = REWARD_WEIGHTS
    learn_reward_scale: float = LEARN_REWARD_SCALE
    checkpoint_every: int = 50                 # keep a model every N episodes
    resume_every: int = 10                     # crash-safe resume point every N episodes
    log_transitions: bool = True               # write every raw step to transitions.jsonl
    hyper: dict = field(default_factory=dict)  # agent hyperparameters (agents/__init__.py make_agent)

    def as_dict(self):
        return asdict(self)
