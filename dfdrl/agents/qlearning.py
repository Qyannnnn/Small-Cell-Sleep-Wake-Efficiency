"""Tabular Q-learning agent (report Section 3.5.4, Algorithm 3.3): the non-deep reference.

The same 10 state inputs are grouped into bins, giving a table of 5,400 states x 4 actions. Each table entry is
updated with the Q-learning rule (Watkins & Dayan, 1992). The step size of an entry falls with its number of visits,
max(alpha_min, 1 / n^w), so rarely seen entries learn fast and often seen entries settle (Even-Dar & Mansour, 2003).
FedAvg averages the tables entry by entry, weighted by how often each agent visited that entry.
"""
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from ..simulator import ACTION_DIM
from .base import Agent, epsilon_greedy

MODE = slice(3, 7)       # the one-hot operating mode inside the state


# ---- state -> table row ----

class StateDiscretiser:
    """Bin edges of each continuous state input (0-1); the mode comes from the one-hot block.
    traffic 5 x buffer 5 x SINR 3 x mode 4 x dwell 3 x transition 2 x free MBS capacity 3 = 5,400 rows."""
    EDGES = dict(traffic=[0.1, 0.25, 0.5, 0.75], buffer=[0.05, 0.2, 0.5, 0.8], sinr=[1 / 3, 2 / 3],
                 dwell=[1e-9, 0.5], transition=[1e-9], mbs_free=[1 / 3, 2 / 3])

    # Q fix round 2 (28 Nov 2026): 'fine' = 10 traffic bins instead of 5, placed where the traffic input really is.
    # Measured (results/diagnose-qlearning-active_20261127-2345/traffic_feature.txt): mean traffic input 0.05 at
    # load 0.3, 0.08 at 0.5, 0.16 at 1.0 (~0.16 x load), so the original edges 0.1 / 0.25 / ... put loads 0.3-0.6 in
    # one row and used only 2-3 of the 5 bins. Fine edges = traffic input at loads 0.25, 0.4, 0.55, 0.7, 0.85, 1.0,
    # 1.25, 1.5, 1.75. 10,800 rows. 'coarse' = the original 5,400-row table (default; every earlier model).
    FINE_TRAFFIC = [0.04, 0.064, 0.088, 0.112, 0.136, 0.16, 0.2, 0.24, 0.28]

    # Q fix round 9 (28 Nov 2026): 'fine' buffer = 10 bins instead of 5. Measured (results/pilot-v22b-q-fix9_...,
    # buffer_feature.txt): while an SBS sleeps its queue is 0-3 packets at the median and 4-16 at p99 (buffer input =
    # queue / q_max 100), so the original edges 0.05 / 0.2 / 0.5 / 0.8 put 83-99.6 % of sleeping steps in bin 0 and
    # never use bins 2-4: the table cannot see the queue building up, so it cannot learn when to wake. Fine edges =
    # 1, 2, 3, 4, 5, 7, 10, 15, 25 packets. 'coarse' = the original edges (default; every earlier model).
    FINE_BUFFER = [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.1, 0.15, 0.25]

    def __init__(self, traffic_bins='coarse', buffer_bins='coarse'):
        self.EDGES = dict(self.EDGES)
        if traffic_bins == 'fine':
            self.EDGES['traffic'] = self.FINE_TRAFFIC
        if buffer_bins == 'fine':
            self.EDGES['buffer'] = self.FINE_BUFFER
        e = self.EDGES
        self.sizes = [len(e['traffic']) + 1, len(e['buffer']) + 1, len(e['sinr']) + 1, 4,
                      len(e['dwell']) + 1, len(e['transition']) + 1, len(e['mbs_free']) + 1]
        self.n_states = int(np.prod(self.sizes))

    def row(self, state):
        e, s = self.EDGES, np.asarray(state, dtype=np.float64)
        parts = [int(np.digitize(s[0], e['traffic'])), int(np.digitize(s[1], e['buffer'])),
                 int(np.digitize(s[2], e['sinr'])), int(np.argmax(s[MODE])),
                 int(np.digitize(s[7], e['dwell'])), int(np.digitize(s[8], e['transition'])),
                 int(np.digitize(s[9], e['mbs_free']))]
        return int(np.ravel_multi_index(parts, self.sizes))


class QTable(nn.Module):
    """Q-values and visit counts (a torch module only so it saves and loads like the networks)."""

    def __init__(self, n_states, q_init=0.0):
        super().__init__()
        self.q = nn.Parameter(torch.full((n_states, ACTION_DIM), float(q_init), dtype=torch.float64),
                              requires_grad=False)
        self.register_buffer('visits', torch.zeros(n_states, ACTION_DIM, dtype=torch.float64))


class Pending:
    """Table updates waiting for train_step (one per step)."""

    def __init__(self):
        self.buffer = []

    def __len__(self):
        return len(self.buffer)


class NoOptimizer:
    def state_dict(self):
        return {}


# ---- the agent ----

class QLearningAgent(Agent):
    algo = 'qlearning'

    def __init__(self, learning_rate=0.05, gamma=0.99, explore_active_prob=0.5, n_step=1, q_init=40.0,
                 alpha_power=0.7, lr_final_fraction=1.0, anneal_updates=0, traffic_bins='coarse',
                 buffer_bins='coarse'):
        super().__init__()
        self.config = dict(learning_rate=learning_rate, gamma=gamma, explore_active_prob=explore_active_prob,
                           n_step=n_step, q_init=q_init, alpha_power=alpha_power, traffic_bins=traffic_bins,
                           buffer_bins=buffer_bins,
                           lr_final_fraction=lr_final_fraction, anneal_updates=anneal_updates)
        self.alpha, self.gamma = learning_rate, gamma

        # Step-size floor decay (v22, convergence, same rule as the DDQN / PPO learning-rate decay): the minimum step
        # alpha falls linearly to alpha x lr_final_fraction over anneal_updates updates ([29] Razzac 2023).
        # 1.0 or 0 updates = constant floor (up to v21).
        self.base_alpha, self.lr_final_fraction, self.anneal_updates = learning_rate, lr_final_fraction, anneal_updates
        self.explore_active_prob = explore_active_prob

        # Step size of entry (s, a) = max(alpha, 1 / n(s, a)^alpha_power); alpha_power 0 = fixed alpha.
        self.alpha_power = float(alpha_power)

        # Every entry starts near the expected return, so ACTIVE (tried most during warm-up) does not win only
        # because it was tried first; then only experience decides.
        self.discretiser = StateDiscretiser(traffic_bins, buffer_bins)
        self.online_network = QTable(self.discretiser.n_states, q_init)
        self.target_network = self.online_network
        self.optimizer = NoOptimizer()
        self.replay_buffer = Pending()

        # n-step return as for DDQN; 1 = one-step Q-learning (the final setting).
        self.n_step = int(n_step)
        self.nstep_queue = deque()

    # ---- acting ----

    def select_action(self, state, action_mask, explore=True):
        def best(mask):
            q = self.online_network.q[self.discretiser.row(state)].numpy().copy()
            q[~mask] = -np.inf
            return int(np.argmax(q))
        return epsilon_greedy(best, action_mask, self.epsilon, self.explore_active_prob, explore)

    # ---- remembering ----

    def store_transition(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        step = (np.asarray(state, dtype=np.float32), int(action), float(reward),
                np.asarray(next_state, dtype=np.float32), bool(done), np.asarray(next_action_mask, dtype=np.float32))
        if self.n_step == 1:
            self.replay_buffer.buffer[:] = [step]
            return
        self.nstep_queue.append(step)
        if len(self.nstep_queue) == self.n_step:
            self._queue_oldest()
        if done:
            while self.nstep_queue:
                self._queue_oldest()

    def _queue_oldest(self):
        items = list(self.nstep_queue)
        ret = sum((self.gamma ** k) * items[k][2] for k in range(len(items)))
        state, action = items[0][:2]
        _, _, _, next_state, done, next_mask = items[-1]
        self.replay_buffer.buffer.append((state, action, ret, next_state, done, next_mask, self.gamma ** len(items)))
        self.nstep_queue.popleft()

    # ---- learning: apply the waiting table updates ----

    def train_step(self):
        if not self.replay_buffer.buffer:
            return None
        q, visits = self.online_network.q.data, self.online_network.visits
        if self.anneal_updates > 0 and self.lr_final_fraction != 1.0:
            progress = min(1.0, self.training_steps / self.anneal_updates)
            self.alpha = self.base_alpha * (1 - progress * (1 - self.lr_final_fraction))
        errors = []
        for item in self.replay_buffer.buffer:
            state, action, ret, next_state, done, next_mask = item[:6]
            disc = item[6] if len(item) > 6 else self.gamma ** self.n_step
            s, s2 = self.discretiser.row(state), self.discretiser.row(next_state)
            nxt = q[s2].clone()
            nxt[torch.as_tensor(next_mask < 0.5)] = -math.inf
            target = ret + (0.0 if done else disc * float(nxt.max()))
            td = target - float(q[s, action])
            visits[s, action] += 1
            step = max(self.alpha, float(visits[s, action]) ** -self.alpha_power) if self.alpha_power > 0 else self.alpha
            q[s, action] += step * td
            self.training_steps += 1
            errors.append(td * td)
        self.replay_buffer.buffer.clear()
        return float(np.mean(errors))

    # ---- federated learning: visit-weighted average of the tables ----

    def sample_count(self):
        return float(self.online_network.visits.sum())

    @classmethod
    def federated_average(cls, agents):
        """Entry (s, a) becomes the average of the agents' entries, weighted by their visits of (s, a); entries no
        agent visited stay the plain mean (all equal at the start value)."""
        qs = torch.stack([a.online_network.q.data for a in agents])
        ns = torch.stack([a.online_network.visits for a in agents])
        total = ns.sum(0)
        avg = torch.where(total > 0, (qs * ns).sum(0) / total.clamp(min=1), qs.mean(0))
        changes = [float((qs[i] - avg).abs().sum()) for i in range(len(agents))]
        for a in agents:
            a.online_network.q.data.copy_(avg)
        return changes

    # ---- saving ----

    def model_state(self):
        return dict(online=self.online_network.state_dict(), target=self.online_network.state_dict(), optimizer={})

    def load_model_state(self, state):
        self.online_network.load_state_dict(state['online'])
