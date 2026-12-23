"""Reference reward, written separately from dfdrl/reward.py, used by tests/check_reward.py.

The five reward terms in real units, each times a fixed multiplier = weight x 400 / full size:
  W saved (full 22.7 W), Mbit/s delivered (full R_ref), % packets dropped (full 100%), delay ms (full 50 ms),
  switches (full 1). Gains (energy, throughput) are added, penalties (loss, delay, switching) subtracted.
"""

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


def reward_parts(terms, metrics, weights, r_ref_mbps):
    """Signed reward points of each term (energy, throughput, -loss, -delay, -switching); their sum is the reward."""
    sign = [1, 1, -1, -1, -1]
    k = multipliers(weights, r_ref_mbps)
    return [s * m * x for s, m, x in zip(sign, k, real_ingredients(terms, metrics))]
