"""Per-step reward of one SBS, shared by the training, evaluation and baseline scripts (--reward-mode).

cp2  (up to v20): r = wE*E + wR*R - wL*L - wD*D - wC*C with the CP2 Table 5 terms, each 0-1 (E = saved power / 22.7 W,
      R = min(1, Mbps / R_ref), L = drop fraction, D = min(1, delay / 50 ms), C = 1 if a switch starts), so r is
      about -5 to +3.
real (v21, supervisor 10 Nov 2026 + user OK 12 Nov): the same five ingredients in real units, each times a fixed
      multiplier = weight x 400 / full size:
        W saved (full 22.7 W), Mbps delivered (full R_ref), % packets dropped (full 100%), delay ms (full 50 ms),
        switches (full 1).
      With weights 1 2 3 2 0.2 that is 17.6 per W, 30.8 per Mbps (R_ref 26), 12 per %, 16 per ms, 80 per switch.
      The balance between the terms is the CP2 one; only units and size change (about x400), so training curves run
      from about -100..-300 to +300..+400 (results/check-v21-served-sinr_20261112-1720/reward_preview2.txt,
      v20_rewards_x400.txt). Unlike CP2, Mbps is not capped at R_ref (a real value).
CP2 gives normalised 0-1 terms; the real mode is a supervisor-requested change (methodology note needed)."""

SCALE = 400                 # points for a term at its full size with weight 1
ACTIVE_POWER_W = 22.7       # CP2 P_active
MAX_DELAY_MS = 50.0         # CP2 D_max
MBIT_PER_PACKET = 1200 * 8 / 1e6
STEP_S = 0.001
NAMES = ['energy', 'throughput', 'loss', 'delay', 'switching']


def real_ingredients(terms, metrics):
    """The five ingredients in real units, from the CP2 terms and the simulator metrics of one SBS for one step.
    W saved = E x 22.7 W; Mbps from the delivered packets (uncapped); % dropped = L x 100;
    delay ms = D x 50 ms (CP2 delay of delivered + waiting packets, capped at D_max); switches = C."""
    mbps = float(metrics['delivered_packets']) * MBIT_PER_PACKET / STEP_S
    return [terms[0] * ACTIVE_POWER_W, mbps, terms[2] * 100, terms[3] * MAX_DELAY_MS, terms[4]]


def multipliers(weights, r_ref_mbps):
    """Points per unit of each real ingredient: weight x SCALE / full size."""
    full = [ACTIVE_POWER_W, r_ref_mbps, 100.0, MAX_DELAY_MS, 1.0]
    return [w * SCALE / f for w, f in zip(weights, full)]


def reward_parts(mode, terms, metrics, weights, r_ref_mbps):
    """Signed reward points of each term (energy, throughput, -loss, -delay, -switching); their sum is the reward."""
    sign = [1, 1, -1, -1, -1]
    if mode == 'cp2':
        return [s * w * float(t) for s, w, t in zip(sign, weights, terms)]
    if mode == 'real':
        k = multipliers(weights, r_ref_mbps)
        return [s * m * x for s, m, x in zip(sign, k, real_ingredients(terms, metrics))]
    raise ValueError(f'unknown reward mode {mode}')
