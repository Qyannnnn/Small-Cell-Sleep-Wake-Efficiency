"""Simulated network set-ups ("environments") shared by the experiment scripts (--env).

v9  : 1 MBS + 7 SBS, 2 UEs per SBS on a 15 m ring, all outdoor; SBS i offers load*(0.7+0.1 i). Used up to v9.
v10 : 1 MBS + 5 SBS (pentagon, 100 m from the MBS), U{5..10} UEs per SBS at U(10, 70) m and a uniform angle, 80% indoor
      (3GPP O2I building loss, 80% low-loss / 20% high-loss), traffic grows with the UEs (SBS i offers
      load * count_i / 60), UEs attach for 1 s before the first step. CP2 normalisation references calibrated from
      always-ACTIVE measurements of this layout (2026-10-26): lambda_max 2 packets per step, R_ref 32 Mbps,
      SINR scale 20-70 dB.
"""
COMMON_V9 = ['--backend', 'nr', '--agents', '7', '--sbs', '7', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload']
ENVS = {
    'v9': dict(sbs=7, random_ues=False, args=COMMON_V9),
    'v10': dict(sbs=5, random_ues=True, args=[
        '--backend', 'nr', '--agents', '5', '--sbs', '5', '--ues-per-sbs', '2', '--steps', '128', '--mbs-offload',
        '--ues-min', '5', '--ues-max', '10', '--ue-dist-min', '10', '--ue-dist-max', '70', '--ue-traffic-ref', '60',
        '--indoor-share', '0.8', '--o2i-low-loss-share', '0.8',
        '--traffic-ref', '2', '--r-ref-mbps', '32', '--sinr-min-db', '20', '--sinr-max-db', '70']),
}


def sbs_loads(env, load):
    """Per-SBS load factors to pass explicitly (trace rows) so that an episode matches one run with --load <load>.
    In v10 the simulator scales each SBS's factor by its UE count itself, so every SBS gets the episode load."""
    e = ENVS[env]
    return [load] * e['sbs'] if e['random_ues'] else [load * (.7 + .1 * i) for i in range(e['sbs'])]


def n_sbs(common):
    """Number of SBSs in a recorded command-line list (experiment.json 'common')."""
    return int(common[common.index('--sbs') + 1]) if '--sbs' in common else 7
