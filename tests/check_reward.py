"""Check the v22 QoS penalty in dfdrl/reward.py (25 Nov 2026), without the simulator:
1. penalty 0 (v21): the reward equals the old real_reward.py reward exactly, step by step;
2. penalty 400: no penalty while the SBS's last-50-step drop rate is <= 5% or the window has < 20 packets; -400 in
   every step while it is above 5%; the window forgets old steps and resets at a new episode.
Usage: PYTHONPATH=. .venv/bin/python tests/check_reward.py"""
import numpy as np

import real_reward
from dfdrl.reward import RewardFunction

W, RREF = (1, 2, 3, 2, 0.2), 19.3
rng = np.random.default_rng(0)


def metrics(delivered, drops):
    return dict(delivered_packets=delivered, drops=drops)


# ---- 1. penalty off = old reward ----

off = RewardFunction(W, RREF, qos_penalty=0)
for _ in range(500):
    terms = rng.random(5)
    m = metrics(int(rng.integers(0, 6)), int(rng.integers(0, 3)))
    old = sum(real_reward.reward_parts('real', terms, m, W, RREF))
    assert off(terms, m, 0) == old
print('penalty 0 == old reward on 500 random steps: True')


# ---- 2. penalty on ----

on = RewardFunction(W, RREF, qos_penalty=400)
t = np.zeros(5)
q = [on.parts(t, metrics(1, 0), 0)[-1] for _ in range(30)]            # 30 packets, no drop
assert all(x == 0 for x in q)
q = on.parts(t, metrics(1, 1), 0)[-1]                                 # 1 drop of 32 packets = 3.1%: no penalty
assert q == 0
q = [on.parts(t, metrics(0, 1), 0)[-1] for _ in range(2)]             # 3 of 33 = 9%: penalty
assert q[-1] == -400
assert on.parts(t, metrics(5, 0), 1)[-1] == 0                         # another SBS has its own window
q = [on.parts(t, metrics(1, 0), 0)[-1] for _ in range(50)]            # the drops leave the 50-step window
assert q[-1] == 0
few = RewardFunction(W, RREF, qos_penalty=400)
assert few.parts(t, metrics(0, 1), 0)[-1] == 0                        # 1 packet only: too few to judge
on.reset()
assert on.history == {}
print('penalty 400: off below 5% / few packets, -400 above 5%, window slides, reset per episode: True')
print('check_reward PASS')
