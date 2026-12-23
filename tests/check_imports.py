"""Quick check that every module of the dfdrl package imports and the agents build (no simulator needed)."""
import numpy as np

from dfdrl.agents import make_agent
from dfdrl.config import V21, V22
import dfdrl.evaluator  # noqa: F401
import dfdrl.trainer  # noqa: F401

state, mask = np.zeros(10, dtype=np.float32), np.ones(4)
state[3] = 1
for algo in ('ddqn', 'ppo', 'qlearning'):
    a = make_agent(algo)
    a.epsilon = 0.5
    act = a.select_action(state, mask)
    assert act in range(4)
    print(algo, 'ok, action', act)
print('v21 flags:', ' '.join(V21.simulator_flags(13, 0.5)[:6]), '...')
print('v22 flags:', ' '.join(V22.simulator_flags(13, 0.5)))
