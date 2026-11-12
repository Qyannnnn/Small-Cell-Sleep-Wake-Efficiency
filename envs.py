"""Simulated network set-ups ("environments") shared by the experiment scripts (--env).

v9  : 1 MBS + 7 SBS, 2 UEs per SBS on a 15 m ring, all outdoor; SBS i offers load*(0.7+0.1 i). Used up to v9.
v10 : 1 MBS + 5 SBS (pentagon, 100 m from the MBS), U{5..10} UEs per SBS at U(10, 70) m and a uniform angle, 80% indoor
      (3GPP O2I building loss, 80% low-loss / 20% high-loss), traffic grows with the UEs (SBS i offers
      load * count_i / 60), UEs attach for 1 s before the first step. CP2 normalisation references calibrated from
      always-ACTIVE measurements of this layout (2026-10-26): lambda_max 2 packets per step, R_ref 32 Mbps,
      SINR scale 20-70 dB.
v12 : the v10 layout with a 100 MHz SBS carrier (3GPP n78; 20 MHz before). At 20 MHz neighbour-SBS interference
      capped a 5-10 UE cell at about 23 Mbps, so v10 traffic had to be light (under 1 packet/ms per SBS) and a sleeping
      SBS never filled its buffer: its packets expired after wake-up and agents learned to stay asleep. At 100 MHz
      SBS i offers load * count_i / 10 (mean 4.9 packets/ms at load 1, as in v9), always-ACTIVE loses 1.55% at load 1
      and an always-asleep SBS overflows at once (results/calibration-v12-100mhz_20261028-2145). References:
      lambda_max 12 packets per step (p99 at load 1), R_ref 85 Mbps (saturated throughput, results/capacity-v10_20261028-2120),
      SINR scale 40-80 dB (SBS SINR p5 44, p95 73).
v13 : v12 with the MBS at 43 dBm (23 dBm, the SBS power, before) and 23% less traffic per UE (SBS i offers
      load * count_i / 13). In the v12 w_L sweep the agents slept at low load and lost 14.5%: the 23 dBm MBS could not
      reach indoor UEs of sleeping SBSs. At 43 dBm an all-asleep network loses 0-0.9% at load 0.1
      (results/mbs-power-v12_20261101-2100). Always ACTIVE at load 1 loses 0.9-2.7% on four layouts and 6.4% on the
      validation layout (cell-edge UEs; results/calibration-v13-traffic_20261101-2105). lambda_max 9 (p99 at load 1).
v14 : v9 (7 SBS x 2 UEs, all outdoor, 20 MHz, MBS 23 dBm) with only the UE-SBS distance changed: each UE at U(10, 50) m
      and a uniform angle (50 m = half the 100 m SBS spacing, so every UE stays in its own cell; at up to 70 m some UEs
      were nearer another SBS and lost all packets, results/calibration-v14-distance_20261101-2200 and
      calibration-v14-distance-b_20261101-2215). Farther UEs cut an SBS's capacity (saturated 53 Mbps vs 75), so the
      v9 traffic is halved (always ACTIVE loses 1.7% at load 1, 0% at 0.7; results/calibration-v14-traffic_20261101-2225).
      References from the same runs: lambda_max 8 (p99 at load 1), R_ref 53 Mbps (saturated), SINR scale 20-70 dB.
v15 : 1 MBS + 5 SBS (pentagon, 100 m from the MBS), U{5..10} UEs per SBS at U(10, 50) m and a uniform angle, all outdoor,
      20 MHz, MBS 23 dBm (as v9); traffic grows with the UEs (SBS i offers load * count_i / 20). Always ACTIVE loses 0.5%
      at load 1 and 4.5% at 1.5; references lambda_max 7 (p99 at load 1), R_ref 38 Mbps (saturated), SINR scale 40-80 dB
      (SBS SINR p5 46, p95 68) (results/calibration-v15-5sbs-50m_20261101-2300).
v16 : v15 with UEs at U(10, 100) m, each UE redrawn until its own SBS is the nearest one (nearest-SBS association;
      UE distance p50 48 m, 20% beyond 75 m). Far UEs cut an SBS's capacity (saturated 26 Mbps vs 38), so traffic per UE
      is halved (SBS i offers load * count_i / 40): always ACTIVE loses 1.9% at load 1 (worst layout 4.2%) and 3.3% at 1.5;
      references lambda_max 5 (p99 at load 1), R_ref 26 Mbps (saturated), SINR scale 30-70 dB (SBS SINR p5 39, p95 66;
      UE SINR p10 26 dB) (results/calibration-v16-5sbs-100m_20261102-1339).
v17 : v16 with the MBS send budget scaled to the traffic (2 packets per 1 ms step instead of 10, queue 20 instead of
      100). In v16 the MBS could carry all the traffic (~6 packets/step at load 1), so every DDQN/PPO grid setting slept
      almost always (13.7% drop at load 1). v9's MBS carried ~24% of its load-1 traffic; with budget 2 all-asleep loses
      0% at load 0.3, 23% at 0.7 and 41% at 1.0, while always ACTIVE is unchanged (1.9% at load 1)
      (results/calibration-v17-mbs_20261102-2156).
v19 : v17 with FIXED users (supervisor layout, 4 Nov 2026): 10, 10, 10, 7, 5 UEs per SBS (42) at the positions in
      layouts/v19-ue-positions.csv (distances spread evenly over 10-100 m, each UE nearest its own SBS), the same in
      every episode (results/topology-v19_20261104-1106/topology.png). Traffic per SBS = load * count_i / 40, as v17.
v21 : v19 with realistic SINR (supervisor, 10 Nov 2026: classes excellent >= 20 dB, good 13-20, fair 0-13, poor < 0;
      v19 users saw 40-80 dB). Same 42 users and directions, pulled in to 10-50 m from their SBS
      (layouts/v21-ue-positions-50m.csv), 1x1 antennas (no 4x4 beamforming gain), all users indoor (3GPP O2I, low-loss
      walls). Always ACTIVE network SINR 23-28 dB (mostly excellent, some good / fair) and drop 1.4 / 3.4 / 6.3% at load 1
      on three seeds (results/calibration-v21-confirm50_20261112-1815); 10-60 m and 10-100 m lost too many packets
      (results/calibration-v21-layout_20261112-1715, -confirm_20261112-1745). Traffic unchanged, so lambda_max 5 and
      R_ref 26 Mbps are kept; state SINR scale 10-40 dB (per-SBS state SINR p1 10, p5 21, p50 29, p95 34, p99 37 dB).
      MBS at 43 dBm (user OK 12 Nov; 23 dBm before): at 23 dBm indoor users got about -1 dB from the MBS and an all-asleep
      network lost 47% even at load 0.1, so sleeping could never pay. At 43 dBm (own 3.6 GHz carrier, no SBS
      interference) all-asleep loses 0 / 0 / 3.2 / 48% at loads 0.1 / 0.3 / 0.5 / 1 (v17: 0% at 0.3, 41% at 1.0);
      served SINR (SBS link while serving, MBS link while asleep) 23.2 dB Always ACTIVE, 21.7 dB all asleep
      (results/check-v21-served-sinr_20261112-1720).
      Reward in real units (--reward-mode real, real_reward.py; user OK 12 Nov): W saved, Mbps, % dropped, delay ms and
      switches times weight x 400 / full size, same weights 1 2 3 2 0.2 -> about -100..-300 to +300..+400 per step.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent

COMMON_V9 = ['--backend', 'nr', '--agents', '7', '--sbs', '7', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload']
ENVS = {
    'v9': dict(sbs=7, random_ues=False, args=COMMON_V9),
    'v10': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '70', '--ue-traffic-ref', '60',
        '--indoor-share', '0.8', '--o2i-low-loss-share', '0.8',
        '--traffic-ref', '2', '--r-ref-mbps', '32', '--sinr-min-db', '20', '--sinr-max-db', '70']),
    'v12': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '70', '--ue-traffic-ref', '10',
        '--indoor-share', '0.8', '--o2i-low-loss-share', '0.8', '--sbs-bandwidth-mhz', '100',
        '--traffic-ref', '12', '--r-ref-mbps', '85', '--sinr-min-db', '40', '--sinr-max-db', '80']),
    'v13': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '70', '--ue-traffic-ref', '13',
        '--indoor-share', '0.8', '--o2i-low-loss-share', '0.8', '--sbs-bandwidth-mhz', '100', '--mbs-tx-power-dbm', '43',
        '--traffic-ref', '9', '--r-ref-mbps', '85', '--sinr-min-db', '40', '--sinr-max-db', '80']),
    'v14': dict(sbs=7, random_ues=False, args=COMMON_V9 + [
        '--ue-dist-random', '--ue-dist-min', '10', '--ue-dist-max', '50', '--traffic-scale', '0.5',
        '--traffic-ref', '8', '--r-ref-mbps', '53', '--sinr-min-db', '20', '--sinr-max-db', '70']),
    'v15': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '50', '--ue-traffic-ref', '20',
        '--traffic-ref', '7', '--r-ref-mbps', '38']),
    'v16': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '100', '--ue-nearest-home',
        '--ue-traffic-ref', '40', '--traffic-ref', '5', '--r-ref-mbps', '26', '--sinr-min-db', '30', '--sinr-max-db', '70']),
    'v17': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '100', '--ue-nearest-home',
        '--ue-traffic-ref', '40', '--traffic-ref', '5', '--r-ref-mbps', '26', '--sinr-min-db', '30', '--sinr-max-db', '70',
        '--mbs-packets-per-step', '2', '--mbs-capacity', '20']),

    # v19 (supervisor layout, 4 Nov): the v17 network (5 SBS on a 100 m ring, MBS 2 packets/ms, queue 20),
    # but FIXED users: 10, 10, 10, 7, 5 per SBS at the positions in layouts/v19-ue-positions.csv (10-100 m),
    # the same in every episode. Traffic per SBS still grows with its UE count (ue-traffic-ref 40, as v17).
    # Reward weights (user decision 4 Nov, "closer to real networks"): E 1, R 2, L 3, D 2, C 0.2 for every agent,
    # so validation, tests and always ACTIVE are scored with the same reward the agents train on.
    'v19': dict(sbs=5, random_ues=False, ue_scaled=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ue-positions', str(HERE / 'layouts' / 'v19-ue-positions.csv'),
        '--ue-traffic-ref', '40', '--traffic-ref', '5', '--r-ref-mbps', '26', '--sinr-min-db', '30', '--sinr-max-db', '70',
        '--mbs-packets-per-step', '2', '--mbs-capacity', '20',
        '--weights', '1', '2', '3', '2', '0.2']),

    # v21 (supervisor 10 Nov): the v19 network with realistic SINR. Users pulled in to 10-50 m, 1x1 antennas,
    # all users indoor with low-loss walls; state SINR scale 10-40 dB; MBS 43 dBm. Traffic, MBS budget and weights as v19
    # Reward in real units (real_reward.py), same weights for every agent; agents learn from reward / 400
    # (--learn-reward-scale 0.0025, about the CP2 size they were tuned on), results show the real reward.
    'v21': dict(sbs=5, random_ues=False, ue_scaled=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ue-positions', str(HERE / 'layouts' / 'v21-ue-positions-50m.csv'),
        '--antenna-side', '1', '--indoor-share', '1', '--o2i-low-loss-share', '1',
        '--ue-traffic-ref', '40', '--traffic-ref', '5', '--r-ref-mbps', '26', '--sinr-min-db', '10', '--sinr-max-db', '40',
        '--mbs-packets-per-step', '2', '--mbs-capacity', '20', '--mbs-tx-power-dbm', '43',
        '--weights', '1', '2', '3', '2', '0.2', '--reward-mode', 'real', '--learn-reward-scale', '0.0025']),
}


def sbs_loads(env, load):
    """Per-SBS load factors to pass explicitly (trace rows) so that an episode matches one run with --load <load>.
    In v10 and later (random UEs, or the v19 fixed layout: ue_scaled) the simulator scales each SBS's factor by its UE
    count itself, so every SBS gets the episode load."""
    e = ENVS[env]
    scaled = e.get('ue_scaled', e['random_ues'])
    return [load] * e['sbs'] if scaled else [load * (.7 + .1 * i) for i in range(e['sbs'])]


def n_sbs(common):
    """Number of SBSs in a recorded command-line list (experiment.json 'common')."""
    return int(common[common.index('--sbs') + 1]) if '--sbs' in common else 7
