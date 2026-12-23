"""Check the learning-rate decay of the final runs without the simulator: the DDQN learning rate and the Q-learning
step floor fall linearly to 10% at anneal_updates, then stay there.
Usage: PYTHONPATH=. .venv/bin/python tests/check_decay.py"""
import numpy as np

from dfdrl.agents import DDQNAgent, QLearningAgent


def transitions(n, seed):
    rng = np.random.default_rng(seed)
    for t in range(n):
        s = rng.random(10).astype(np.float32)
        s2 = rng.random(10).astype(np.float32)
        yield s, int(rng.integers(4)), float(rng.normal()), s2, t % 50 == 49, np.ones(4), np.ones(4)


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
