"""Reward of one SBS for one 1 ms step (report Section 3.4.3).

    r = w_E * energy saved + w_R * throughput - w_L * packet loss - w_D * delay - w_C * switching - QoS penalty

The simulator gives each of the first five terms on a 0-1 scale (CP2 Table 5). The reward uses them in real units,
each multiplied by a fixed number of points (supervisor, 10 Nov 2026), so the training curves run from about
-hundreds to +hundreds:
    energy saved in W (full size 22.7 W, P_active of [40]), throughput in Mbit/s (full size R_ref),
    packet loss in % (full size 100%), delay in ms (full size 50 ms = D_max), switching (1 per started switch).
Points per unit = weight x 400 / full size, so a term at its full size with weight 1 gives 400 points.

QoS penalty (v22, 25 Nov 2026). With the five terms alone, deep sleep earns about +380 energy points per step while
even a 70% packet drop costs only about -310 loss points (results/grid-v22_20261124-1417/reward_by_load.txt), so every
agent learned to over-sleep and break the 5% drop limit. Following the threshold penalty of Huang et al. 2026
(IEEE TCCN, Eq. (23): an extra penalty P_F whenever the outage probability exceeds its threshold), an SBS now gets an
extra penalty of `qos_penalty` points in every step in which its recent drop rate is above the QoS limit:
    recent drop rate = dropped / (delivered + dropped) over its last `window` steps (50 = the packet deadline),
    counted only once the window holds at least `min_packets` packets (so one early drop cannot trigger it).
qos_penalty = 400 = the full size of a term, i.e. more than the whole energy reward of deep sleep, so breaking the
limit can never pay. 0 = no penalty (up to v21).
"""
from collections import deque

from .simulator import TERMS

SCALE = 400.0                  # points for a term at its full size with weight 1
ACTIVE_POWER_W = 22.7          # P_active, full-load SBS power [40]
MAX_DELAY_MS = 50.0            # D_max, packet deadline
STEP_S = 0.001
SIGN = (1, 1, -1, -1, -1)      # energy and throughput are rewarded, the other three penalised
NAMES = TERMS + ('qos',)       # names of the reward parts (r_energy ... r_switching, r_qos in steps.csv)


class RewardFunction:

    def __init__(self, weights, r_ref_mbps, qos_penalty=0.0, qos_limit=0.05, window=50, min_packets=20,
                 packet_bytes=1200):
        self.weights = tuple(float(w) for w in weights)
        self.mbit_per_packet = packet_bytes * 8 / 1e6
        full = (ACTIVE_POWER_W, r_ref_mbps, 100.0, MAX_DELAY_MS, 1.0)
        self.points_per_unit = [w * SCALE / f for w, f in zip(self.weights, full)]
        self.qos_penalty, self.qos_limit = float(qos_penalty), float(qos_limit)
        self.window, self.min_packets = int(window), int(min_packets)
        self.history = {}

    def reset(self):
        """Start of an episode: forget every SBS's recent packets."""
        self.history = {}

    def real_units(self, terms, metrics):
        """The five terms in real units: W saved, Mbit/s delivered (not capped), % dropped, delay ms, switches."""
        mbps = float(metrics['delivered_packets']) * self.mbit_per_packet / STEP_S
        return [terms[0] * ACTIVE_POWER_W, mbps, terms[2] * 100, terms[3] * MAX_DELAY_MS, terms[4]]

    def qos_part(self, sbs, metrics):
        """-qos_penalty if the SBS's drop rate over its last `window` steps is above the limit, else 0."""
        h = self.history.setdefault(sbs, deque(maxlen=self.window))
        h.append((float(metrics['drops']), float(metrics['delivered_packets'])))
        dropped = sum(d for d, _ in h)
        total = dropped + sum(ok for _, ok in h)
        if self.qos_penalty and total >= self.min_packets and dropped / total > self.qos_limit:
            return -self.qos_penalty
        return 0.0

    def parts(self, terms, metrics, sbs=0):
        """Signed points of each part (energy, throughput, -loss, -delay, -switching, -QoS); their sum is the
        reward. Call once per SBS per step (the QoS part keeps each SBS's recent packets)."""
        five = [s * k * x for s, k, x in zip(SIGN, self.points_per_unit, self.real_units(terms, metrics))]
        return five + [self.qos_part(sbs, metrics)]

    def __call__(self, terms, metrics, sbs=0):
        return float(sum(self.parts(terms, metrics, sbs)))
