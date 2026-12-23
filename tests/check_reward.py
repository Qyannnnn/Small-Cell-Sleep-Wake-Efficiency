"""Check the reward of dfdrl/reward.py without the simulator:
1. with the QoS penalty off (as in the final runs) it equals the separate reference reward, step by step;
2. the optional QoS penalty (not used in the final runs) works as described in dfdrl/reward.py.
Usage: PYTHONPATH=. .venv/bin/python tests/check_reward.py"""
import numpy as np

from tests import reference_reward
from dfdrl.reward import RewardFunction

W, RREF = (1, 2, 3, 2, 0.2), 19.3
rng = np.random.default_rng(0)


def metrics(delivered, drops):
    return dict(delivered_packets=delivered, drops=drops)


# ---- 1. penalty off = reference reward ----

off = RewardFunction(W, RREF, qos_penalty=0)
for _ in range(500):
    terms = rng.random(5)
    m = metrics(int(rng.integers(0, 6)), int(rng.integers(0, 3)))
    old = sum(reference_reward.reward_parts(terms, m, W, RREF))
    assert off(terms, m, 0) == old
print('penalty 0 == reference reward on 500 random steps: True')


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
