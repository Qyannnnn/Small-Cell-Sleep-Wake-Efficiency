"""Check the v22 learning-rate decay (25 Nov 2026) without the simulator:
1. decay OFF (default) gives exactly the same network / table as before the change: compared with the old agents of
   ddqn-agent.py and rl-agents.py (proven identical to the old pipeline) on the same random transitions;
2. decay ON: DDQN learning rate and Q-learning step floor fall linearly to 10% at anneal_updates, then stay there.
Usage: PYTHONPATH=. .venv/bin/python tests/check_decay.py"""
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import torch

from dfdrl.agents import DDQNAgent, QLearningAgent

HERE = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


old_ddqn, old_rl = load('ddqn', 'ddqn-agent.py'), load('rl_agents', 'rl-agents.py')


def transitions(n, seed):
    rng = np.random.default_rng(seed)
    for t in range(n):
        s = rng.random(10).astype(np.float32)
        s2 = rng.random(10).astype(np.float32)
        yield s, int(rng.integers(4)), float(rng.normal()), s2, t % 50 == 49, np.ones(4), np.ones(4)


def feed(agent, seed):
    for tr in transitions(400, seed):
        agent.store_transition(*tr)
        agent.train_step()
    return agent


# ---- 1. decay off = old agents exactly ----

def seeded(make):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    return make()


new = feed(seeded(lambda: DDQNAgent(learning_rate=5e-4, n_step=16, loss='huber', batch_size=32, target_sync=50)), 1)
old = feed(seeded(lambda: old_ddqn.DDQNAgent(learning_rate=5e-4, gamma=0.99, n_step=16, loss_type='huber',
                                              batch_size=32, target_update_interval=50, explore_active_prob=0.5)), 1)
same = all(torch.equal(a, b) for a, b in zip(new.online_network.state_dict().values(),
                                              old.online_network.state_dict().values()))
print('DDQN decay off == old DDQN:', same)
assert same

newq = feed(seeded(lambda: QLearningAgent(learning_rate=0.05, q_init=40.0, alpha_power=0.7)), 2)
oldq = feed(seeded(lambda: old_rl.QLearningAgent(learning_rate=0.05, q_init=40.0, alpha_power=0.7,
                                                  explore_active_prob=0.5, gamma=0.99)), 2)
sameq = torch.equal(newq.online_network.q, oldq.online_network.q)
print('Q-learning decay off == old Q-learning:', sameq)
assert sameq


# ---- 2. decay on ----

d = DDQNAgent(learning_rate=5e-4, batch_size=32, lr_final_fraction=0.1, anneal_updates=200)
lrs = []
for tr in transitions(400, 3):
    d.store_transition(*tr)
    if d.train_step() is not None:
        lrs.append(d.optimizer.param_groups[0]['lr'])
print(f'DDQN lr: first {lrs[0]:.2e}, update 100 {lrs[99]:.2e}, update 200+ {lrs[-1]:.2e}')
assert abs(lrs[0] - 5e-4) < 1e-9 and abs(lrs[-1] - 5e-5) < 1e-12 and abs(lrs[99] - 5e-4 * (1 - 0.9 * 99 / 200)) < 1e-9

q = QLearningAgent(learning_rate=0.05, alpha_power=0.7, lr_final_fraction=0.1, anneal_updates=200)
floors = []
for tr in transitions(400, 4):
    q.store_transition(*tr)
    q.train_step()
    floors.append(q.alpha)
print(f'Q floor: first {floors[0]:.4f}, step 100 {floors[99]:.4f}, end {floors[-1]:.4f}')
assert abs(floors[0] - 0.05) < 1e-12 and abs(floors[-1] - 0.005) < 1e-12
print('check_decay PASS')
