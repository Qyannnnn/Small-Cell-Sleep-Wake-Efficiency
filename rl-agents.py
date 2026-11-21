"""Comparison agents for the DF-DRL-ASM framework: masked PPO and tabular Q-learning.

Both expose the same interface as DDQNAgent (ddqn-agent.py) so the trainer, FedAvg, logging and
evaluation code is shared:
    select_action(state, mask, explore=True) -> action
    store_transition(state, action, reward, next_state, done, mask, next_mask)
    train_step() -> loss or None
    online_network / target_network / optimizer (state_dict), replay_buffer (.buffer, len),
    training_steps, epsilon, sample_count()
Same state (10 inputs), action space (ACTIVE, SM1, SM2, SM3), action mask and reward as DDQN.
"""
import math
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

STATE_DIM = 10
ACTION_DIM = 4
MODE = slice(3, 7)


class _Rollout:
    """On-policy rollout storage; .buffer mirrors ReplayBuffer for fingerprints."""

    def __init__(self):
        self.buffer = []

    def __len__(self):
        return len(self.buffer)


class _NoOptimizer:
    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


# ============================================================
# PPO (clipped surrogate, GAE, masked categorical policy)
# ============================================================

class ActorCritic(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=(64, 64)):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, hidden[0]), nn.Tanh(), nn.Linear(hidden[0], hidden[1]), nn.Tanh(),
                                   nn.Linear(hidden[1], action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, hidden[0]), nn.Tanh(), nn.Linear(hidden[0], hidden[1]), nn.Tanh(),
                                    nn.Linear(hidden[1], 1))

    def forward(self, state, mask):
        logits = self.actor(state).masked_fill(~mask, float('-inf'))
        return torch.distributions.Categorical(logits=logits), self.critic(state).squeeze(-1)


class RunningStats:
    """Running mean and variance of a stream of values (batch-merged Welford), for PPO value normalisation."""

    def __init__(self):
        self.count, self.mean, self.var = 1e-4, 0.0, 1.0

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        n, m, v = len(x), float(x.mean()), float(x.var())
        delta, total = m - self.mean, self.count + n
        self.var = (self.var * self.count + v * n + delta * delta * self.count * n / total) / total
        self.mean += delta * n / total
        self.count = total

    @property
    def std(self):
        return math.sqrt(self.var) + 1e-8


class PPOAgent:
    def __init__(self, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=4, batch_size=64,
                 rollout_length=512, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5, hidden=(64, 64),
                 initial_active_prob=0.5, lr_final_fraction=1.0, anneal_updates=0, target_kl=0.0,
                 value_norm=False, value_clip=False):
        self.gamma, self.gae_lambda, self.clip = gamma, gae_lambda, clip

        # v21 options (equal tuning care for PPO; all off by default = the v20 PPO):
        # - learning-rate anneal: linear from learning_rate to learning_rate * lr_final_fraction over anneal_updates
        #   policy updates (1.0 = constant), so late updates make small, stable changes;
        # - KL early stop: an update stops its remaining epochs once the policy moved more than 1.5 x target_kl
        #   (approximate KL) away from the rollout policy (0 = off);
        # - value normalisation: the critic learns returns scaled by their running mean / std, so its targets stay
        #   about 1 whatever the reward size;
        # - value clipping: the critic's prediction may move at most `clip` from its rollout value per update.
        self.base_lr, self.lr_final_fraction, self.anneal_updates = learning_rate, lr_final_fraction, anneal_updates
        self.target_kl, self.value_norm, self.value_clip = target_kl, value_norm, value_clip
        self.return_stats = RunningStats()
        self.updates = 0
        self.kl_stops = 0
        self.epochs, self.batch_size, self.rollout_length = epochs, batch_size, rollout_length
        self.entropy_coef, self.value_coef, self.max_grad_norm = entropy_coef, value_coef, max_grad_norm
        self.online_network = ActorCritic(hidden=hidden)
        # Initial policy picks ACTIVE with probability initial_active_prob when all four actions are
        # feasible: the PPO counterpart of the ACTIVE-biased exploration used for DDQN/Q-learning.
        if initial_active_prob > 0:
            with torch.no_grad():
                self.online_network.actor[-1].bias[0] += math.log(3 * initial_active_prob / (1 - initial_active_prob))
        self.target_network = self.online_network  # PPO has no target network
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = _Rollout()
        self.training_steps = 0
        self.samples = 0
        self.epsilon = 0.0  # unused; kept for the shared logging interface
        self.batch_size_logged = batch_size

    def sample_count(self):
        return self.samples

    def local_keys(self):
        return ['actor.4.weight', 'actor.4.bias', 'critic.4.weight', 'critic.4.bias']

    def select_action(self, state, action_mask, explore=True):
        s = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        m = torch.as_tensor(np.asarray(action_mask) > 0.5).unsqueeze(0)
        if not m.any():
            raise ValueError('Action mask contains no feasible action.')
        with torch.no_grad():
            dist, _ = self.online_network(s, m)
            action = dist.sample() if explore else dist.probs.argmax(-1)
        return int(action.item())

    def store_transition(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        self.replay_buffer.buffer.append((np.asarray(state, dtype=np.float32), int(action), float(reward),
                                          np.asarray(next_state, dtype=np.float32), bool(done),
                                          np.asarray(action_mask, dtype=np.float32), np.asarray(next_action_mask, dtype=np.float32)))
        self.samples += 1

    def _set_learning_rate(self):
        """v21 linear LR anneal (no change when lr_final_fraction is 1 or anneal_updates is 0)."""
        if getattr(self, 'anneal_updates', 0) <= 0 or getattr(self, 'lr_final_fraction', 1.0) == 1.0:
            return
        progress = min(1.0, self.updates / self.anneal_updates)
        lr = self.base_lr * (1 - progress * (1 - self.lr_final_fraction))
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    def _value(self, raw):
        """Critic output -> value in reward units (undo the v21 value normalisation when it is on)."""
        if getattr(self, 'value_norm', False):
            return raw * self.return_stats.std + self.return_stats.mean
        return raw

    def train_step(self):
        if len(self.replay_buffer) < self.rollout_length:
            return None
        self._set_learning_rate()
        states, actions, rewards, next_states, dones, masks, next_masks = map(np.asarray, zip(*self.replay_buffer.buffer))
        s = torch.as_tensor(states, dtype=torch.float32)
        a = torch.as_tensor(actions, dtype=torch.long)
        m = torch.as_tensor(masks > 0.5)
        with torch.no_grad():
            dist, raw_values = self.online_network(s, m)
            old_logp = dist.log_prob(a)
            _, raw_next = self.online_network(torch.as_tensor(next_states, dtype=torch.float32),
                                              torch.as_tensor(next_masks > 0.5))
            values, next_values = self._value(raw_values), self._value(raw_next)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32)
        dones_t = torch.as_tensor(dones, dtype=torch.float32)
        # GAE; done (end of episode) stops bootstrapping, as for DDQN.
        deltas = rewards_t + self.gamma * (1 - dones_t) * next_values - values
        adv = torch.zeros_like(deltas)
        running = 0.0
        for t in reversed(range(len(deltas))):
            running = deltas[t] + self.gamma * self.gae_lambda * (1 - dones_t[t]) * running
            adv[t] = running
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Critic targets: the returns, or with value normalisation the returns scaled by the updated running stats
        # (the rollout values are re-expressed on the same scale for value clipping).
        value_norm = getattr(self, 'value_norm', False)
        if value_norm:
            self.return_stats.update(returns.numpy())
            mean, std = self.return_stats.mean, self.return_stats.std
            targets, old_v = (returns - mean) / std, (values - mean) / std
        else:
            targets, old_v = returns, values

        losses = []
        n = len(deltas)
        target_kl = getattr(self, 'target_kl', 0.0)
        stop = False
        for _ in range(self.epochs):
            for idx in torch.randperm(n).split(self.batch_size):
                dist, v = self.online_network(s[idx], m[idx])
                logp = dist.log_prob(a[idx])
                ratio = (logp - old_logp[idx]).exp()

                # v21 KL early stop: skip the rest of this update once the policy has moved too far.
                if target_kl > 0:
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1) - (logp - old_logp[idx])).mean())
                    if approx_kl > 1.5 * target_kl:
                        stop = True
                        self.kl_stops += 1
                        break

                policy_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                if getattr(self, 'value_clip', False):
                    v_clipped = old_v[idx] + (v - old_v[idx]).clamp(-self.clip, self.clip)
                    value_loss = torch.max((v - targets[idx]) ** 2, (v_clipped - targets[idx]) ** 2).mean()
                else:
                    value_loss = nn.functional.mse_loss(v, targets[idx])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * dist.entropy().mean()
                self.optimizer.zero_grad()
                loss.backward()
                # Clip actor and critic separately so large value gradients do not shrink the policy step.
                nn.utils.clip_grad_norm_(self.online_network.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.online_network.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.training_steps += 1
                losses.append(float(loss.item()))
            if stop:
                break
        self.replay_buffer.buffer.clear()
        self.updates = getattr(self, 'updates', 0) + 1
        return float(np.mean(losses)) if losses else 0.0


# ============================================================
# Tabular Q-learning (discretised CP2 state)
# ============================================================

# Bin edges for the continuous CP2 state inputs; the mode comes from the one-hot block. Every table uses the same 10
# state inputs, only grouped more or less finely.
#   full  : the table up to v21q2, 5 x 5 x 3 x 4 x 3 x 2 x 3 = 5,400 states. After 600 training episodes only ~10% of its
#           entries had been tried, ~10 times each (v21q2 check, 20 Nov 2026), so the values never settled.
#   small : v21q3 (20 Nov 2026), 3 x 3 x 2 x 4 x 2 x 2 x 2 = 576 states. Edges from the states seen in v21q2 training:
#           traffic / queue split near their thirds (0.22 / 0.41 and 0.17 / 0.54); SINR is 0 while asleep and
#           0.33-0.99 otherwise (median ~0.65) -> 2 levels; dwell, transition and MBS capacity are almost always 0 or not.
TABLES = {
    'full': dict(traffic=[0.1, 0.25, 0.5, 0.75], buffer=[0.05, 0.2, 0.5, 0.8], sinr=[1 / 3, 2 / 3],
                 dwell=[1e-9, 0.5], transition=[1e-9], mbs_free=[1 / 3, 2 / 3]),
    'small': dict(traffic=[0.2, 0.4], buffer=[0.15, 0.5], sinr=[0.6],
                  dwell=[1e-9], transition=[1e-9], mbs_free=[0.5]),
}
BINS = TABLES['full']  # kept for older callers


def table_sizes(table='full'):
    b = TABLES[table]
    return [len(b['traffic']) + 1, len(b['buffer']) + 1, len(b['sinr']) + 1, 4,
            len(b['dwell']) + 1, len(b['transition']) + 1, len(b['mbs_free']) + 1]


def num_states(table='full'):
    return int(np.prod(table_sizes(table)))


NUM_STATES = num_states('full')  # kept for older callers


def table_for_size(n_states):
    """The table design with this many states (evaluation rebuilds a saved Q-table from its shape)."""
    return next(t for t in TABLES if num_states(t) == n_states)


# ---- state -> table row ----
def discretise(state, table='full'):
    b = TABLES[table]
    s = np.asarray(state, dtype=np.float64)
    parts = [int(np.digitize(s[0], b['traffic'])), int(np.digitize(s[1], b['buffer'])),
             int(np.digitize(s[2], b['sinr'])), int(np.argmax(s[MODE])),
             int(np.digitize(s[7], b['dwell'])), int(np.digitize(s[8], b['transition'])),
             int(np.digitize(s[9], b['mbs_free']))]
    return int(np.ravel_multi_index(parts, table_sizes(table)))


class QTable(nn.Module):
    def __init__(self, q_init=0.0, table='full'):
        super().__init__()
        n = num_states(table)
        self.q = nn.Parameter(torch.full((n, ACTION_DIM), float(q_init), dtype=torch.float64), requires_grad=False)
        self.register_buffer('visits', torch.zeros(n, ACTION_DIM, dtype=torch.float64))


class QLearningAgent:
    def __init__(self, learning_rate=0.1, gamma=0.99, explore_active_prob=0.0, epsilon_start=1.0, n_step=1, watkins=False,
                 q_init=0.0, table='full', alpha_power=0.0):
        self.alpha, self.gamma = learning_rate, gamma

        # Step size per table entry (v21q4, 21 Nov 2026). With a fixed alpha 0.05 the 5,400-entry table, each entry
        # visited only ~10 times in 600 episodes, was still climbing at episode 600 (not converged). With
        # alpha_power w > 0 the step of entry (s,a) is max(alpha, 1 / n(s,a)^w), n = its visit count: large for
        # the first visits, shrinking to alpha. The textbook convergence condition for Q-learning (Watkins & Dayan
        # 1992; polynomial rate, Even-Dar & Mansour 2003). 0 = the old fixed alpha.
        self.alpha_power = float(alpha_power)
        self.explore_active_prob = explore_active_prob
        self.epsilon = epsilon_start

        # Table design (TABLES above): only how the state is grouped into rows. The Q-learning rule, epsilon-greedy
        # choice, action mask and FedAvg are the same for every design.
        self.table = table

        # Starting value of every table entry (v21q2 fix, 19 Nov 2026). With 0 and positive rewards, the action tried
        # most (ACTIVE: forced warm-up + exploration) climbs first and the greedy policy never sleeps
        # (results/diag-v21q1-qtable_20261117-1033). Starting near the expected return (reward / (1 - gamma)) puts
        # ACTIVE and the sleep modes level, so only experience decides. 0 = the old behaviour.
        self.online_network = QTable(q_init, table)
        self.target_network = self.online_network  # tabular: no target table
        self.optimizer = _NoOptimizer()
        self.replay_buffer = _Rollout()  # holds the transitions waiting for their table update
        self.training_steps = 0
        self.batch_size = 1

        # n-step returns (v20), the same rule as DDQN (ddqn-agent.py): an update uses the discounted sum of the
        # next n real rewards and the table value n steps later, so a delayed result (energy saved in deep sleep,
        # packets expiring later) reaches the decision that caused it. 1 = plain one-step Q-learning (up to v19).
        self.n_step = int(n_step)
        self.nstep_queue = deque()

        # Watkins cut (v21 Q fix, 15 Nov 2026): Q-learning should learn the value of acting GREEDILY from the next
        # step on. A plain n-step return also counts the random exploratory actions inside the window (e.g. a random
        # deep sleep that locks the SBS asleep for 10 ms), so every action gets blamed for them. With watkins=True the
        # window stops before the first non-greedy action after its first step and bootstraps from the table there.
        self.watkins = bool(watkins)

    def sample_count(self):
        return float(self.online_network.visits.sum())

    def row(self, state):
        """Table row of a state under this agent's table design (agents saved before v21q3 have no .table: full)."""
        return discretise(state, getattr(self, 'table', 'full'))

    def select_action(self, state, action_mask, explore=True):
        mask = np.asarray(action_mask) > 0.5
        feasible = np.flatnonzero(mask)
        if len(feasible) == 0:
            raise ValueError('Action mask contains no feasible action.')
        if explore and random.random() < self.epsilon:
            if mask[0] and random.random() < self.explore_active_prob:
                return 0
            return int(random.choice(feasible.tolist()))
        q = self.online_network.q[self.row(state)].numpy().copy()
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def store_transition(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        step = (np.asarray(state, dtype=np.float32), int(action), float(reward),
                np.asarray(next_state, dtype=np.float32), bool(done), np.asarray(next_action_mask, dtype=np.float32),
                self._is_greedy(state, action, action_mask))
        n = getattr(self, 'n_step', 1)
        if n == 1:
            self.replay_buffer.buffer[:] = [step[:6]]
            return

        # A full window of n steps gives one update for its oldest step; at the end of an episode every remaining
        # step is updated with its shorter (terminal) return, as in ddqn-agent.py.
        self.nstep_queue.append(step)
        if len(self.nstep_queue) == n:
            self._queue_nstep()
        if done:
            while self.nstep_queue:
                self._queue_nstep()

    def _is_greedy(self, state, action, action_mask):
        """True when the action is the table's best feasible action for this state (the Watkins test)."""
        q = self.online_network.q[self.row(state)].numpy().copy()
        q[~(np.asarray(action_mask) > 0.5)] = -np.inf
        return bool(q[int(action)] >= q.max())

    def _queue_nstep(self):
        """Turn the oldest queued step into one update: return of the window, bootstrap from the window's last state.
        Watkins: the window ends before the first later step whose action was not greedy (m steps, discount gamma^m)."""
        items = list(self.nstep_queue)
        m = len(items)
        if getattr(self, 'watkins', False):
            m = next((k for k in range(1, len(items)) if not items[k][6]), len(items))
        ret = sum((self.gamma ** k) * items[k][2] for k in range(m))
        state, action = items[0][:2]
        _, _, _, next_state, done, next_mask = items[m - 1][:6]
        self.replay_buffer.buffer.append((state, action, ret, next_state, done, next_mask, self.gamma ** m))
        self.nstep_queue.popleft()

    def train_step(self):
        """Apply every waiting update (one per step; at an episode end the last n-1 come together). Returns the mean
        squared TD error, or None when nothing was waiting."""
        if not self.replay_buffer.buffer:
            return None
        q, visits = self.online_network.q.data, self.online_network.visits
        bootstrap = self.gamma ** getattr(self, 'n_step', 1)
        errors = []
        for item in self.replay_buffer.buffer:
            state, action, ret, next_state, done, next_mask = item[:6]
            disc = item[6] if len(item) > 6 else bootstrap  # n-step windows carry their own gamma^m (Watkins cut)
            s, s2 = self.row(state), self.row(next_state)
            nxt = q[s2].clone()
            nxt[torch.as_tensor(next_mask < 0.5)] = -math.inf
            target = ret + (0.0 if done else disc * float(nxt.max()))
            td = target - float(q[s, action])
            visits[s, action] += 1
            power = getattr(self, 'alpha_power', 0.0)  # agents saved before v21q4 have none: fixed alpha
            step = max(self.alpha, float(visits[s, action]) ** -power) if power > 0 else self.alpha
            q[s, action] += step * td
            self.training_steps += 1
            errors.append(td * td)
        self.replay_buffer.buffer.clear()
        return float(np.mean(errors))

    @staticmethod
    def federated_average(agents, scope='all'):
        """Visit-weighted FedAvg of Q-tables: entry (s,a) is averaged over the agents that visited it."""
        qs = torch.stack([a.online_network.q.data for a in agents])
        ns = torch.stack([a.online_network.visits for a in agents])
        total = ns.sum(0)
        avg = torch.where(total > 0, (qs * ns).sum(0) / total.clamp(min=1), qs.mean(0))
        changes = [float((qs[i] - avg).abs().sum()) for i in range(len(agents))]
        for a in agents:
            a.online_network.q.data.copy_(avg)
        return changes


def build(algo, **kw):
    if algo == 'ppo':
        return PPOAgent(**kw)
    if algo == 'qlearning':
        return QLearningAgent(**kw)
    raise ValueError(algo)


if __name__ == '__main__':
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    s = np.zeros(STATE_DIM); s[3] = 1
    full = np.ones(4); active_only = np.array([1, 0, 0, 0])
    p = PPOAgent(rollout_length=64, batch_size=16)
    probs = p.online_network(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0), torch.ones(1, 4, dtype=torch.bool))[0].probs.detach()
    assert abs(float(probs[0, 0]) - 0.5) < 0.05, probs
    assert all(p.select_action(s, active_only) == 0 for _ in range(50))
    for t in range(64):
        a = p.select_action(s, full); p.store_transition(s, a, 1.0 if a == 0 else -1.0, s, t == 63, full, full)
    assert p.train_step() is not None and len(p.replay_buffer) == 0 and p.training_steps > 0
    q = QLearningAgent(explore_active_prob=0.5)
    q.epsilon = 0
    for _ in range(200):
        a = q.select_action(s, full); q.store_transition(s, a, 1.0 if a == 2 else 0.0, s, True, full, full); q.train_step()
        q.epsilon = 0.3
    q.epsilon = 0
    assert q.select_action(s, full) == 2 and q.select_action(s, active_only) == 0
    q2 = QLearningAgent(); QLearningAgent.federated_average([q, q2])
    assert torch.equal(q.online_network.q, q2.online_network.q) and float(q2.online_network.q[discretise(s), 2]) > 0.9

    # n-step Q-learning (v20), checked by hand with alpha 1 and gamma 0.5 on four states in different table rows.
    def row(traffic):
        x = np.zeros(STATE_DIM); x[3] = 1; x[0] = traffic
        return x
    s0, s1, s2, s3 = row(0.0), row(0.2), row(0.3), row(0.6)
    assert len({discretise(x) for x in (s0, s1, s2, s3)}) == 4

    # Terminal episode of 3 steps, n = 3: every step gets its full discounted return, no bootstrap.
    q3 = QLearningAgent(learning_rate=1.0, gamma=0.5, n_step=3)
    for x, x2, r, done in [(s0, s1, 1.0, False), (s1, s2, 2.0, False), (s2, s3, 4.0, True)]:
        q3.store_transition(x, 0, r, x2, done, full, full); q3.train_step()
    got = [float(q3.online_network.q[discretise(x), 0]) for x in (s0, s1, s2)]
    assert np.allclose(got, [1 + .5 * 2 + .25 * 4, 2 + .5 * 4, 4.0]), got

    # Non-terminal window, n = 2: return of 2 rewards + gamma^2 * best feasible table value of the state 2 steps later.
    q4 = QLearningAgent(learning_rate=1.0, gamma=0.5, n_step=2)
    q4.online_network.q.data[discretise(s2)] = torch.tensor([8.0, 1.0, 1.0, 100.0], dtype=torch.float64)
    q4.store_transition(s0, 1, 1.0, s1, False, full, full); assert q4.train_step() is None
    q4.store_transition(s1, 2, 2.0, s2, False, full, np.array([1, 1, 1, 0])); q4.train_step()
    assert abs(float(q4.online_network.q[discretise(s0), 1]) - (1 + .5 * 2 + .25 * 8)) < 1e-9
    assert float(q4.online_network.q[discretise(s1), 2]) == 0.0  # its window is not full yet

    # n = 1 gives exactly the one-step rule used up to v19.
    q5 = QLearningAgent(learning_rate=1.0, gamma=0.5, n_step=1)
    q5.online_network.q.data[discretise(s1)] = torch.tensor([6.0, 0, 0, 0], dtype=torch.float64)
    q5.store_transition(s0, 3, 1.0, s1, False, full, full); q5.train_step()
    assert abs(float(q5.online_network.q[discretise(s0), 3]) - (1 + .5 * 6)) < 1e-9

    # v21q3 small table: 576 rows, the same one-step Q-learning rule, and a saved table maps back to its design.
    qs = QLearningAgent(learning_rate=1.0, gamma=0.5, n_step=1, table='small')
    assert qs.online_network.q.shape == (576, ACTION_DIM) and table_for_size(576) == 'small' and table_for_size(5400) == 'full'
    t0, t1 = row(0.1), row(0.5)  # traffic levels 0 and 2 of the small table
    assert discretise(t0, 'small') != discretise(t1, 'small')
    qs.online_network.q.data[discretise(t1, 'small')] = torch.tensor([6.0, 0, 0, 0], dtype=torch.float64)
    qs.store_transition(t0, 3, 1.0, t1, False, full, full); qs.train_step()
    assert abs(float(qs.online_network.q[discretise(t0, 'small'), 3]) - (1 + .5 * 6)) < 1e-9
    qs2 = QLearningAgent(table='small'); QLearningAgent.federated_average([qs, qs2])
    assert torch.equal(qs.online_network.q, qs2.online_network.q)

    # v21q4 visit-count step: first visit step 1 (value = target), second 2^-0.5, then never below alpha. Terminal
    # reward 10 each time, start 40: 40 -> 10 (step 1) -> stays 10. Old agents (no alpha_power) keep the fixed alpha.
    qa = QLearningAgent(learning_rate=0.05, gamma=0.5, n_step=1, q_init=40.0, alpha_power=0.5)
    qa.store_transition(s0, 1, 10.0, s1, True, full, full); qa.train_step()
    assert abs(float(qa.online_network.q[discretise(s0), 1]) - 10.0) < 1e-9
    qa.store_transition(s0, 1, 4.0, s1, True, full, full); qa.train_step()
    assert abs(float(qa.online_network.q[discretise(s0), 1]) - (10 + 2 ** -0.5 * (4 - 10))) < 1e-9
    qa.online_network.visits[discretise(s0), 1] = 1e6
    before = float(qa.online_network.q[discretise(s0), 1])
    qa.store_transition(s0, 1, before + 1, s1, True, full, full); qa.train_step()
    assert abs(float(qa.online_network.q[discretise(s0), 1]) - (before + 0.05)) < 1e-9  # floor = alpha
    old = QLearningAgent(learning_rate=0.05, gamma=0.5, q_init=40.0); del old.alpha_power
    old.store_transition(s0, 1, 10.0, s1, True, full, full); old.train_step()
    assert abs(float(old.online_network.q[discretise(s0), 1]) - (40 + 0.05 * (10 - 40))) < 1e-9
    print(f'rl-agents self-test PASS (Q-table full {NUM_STATES} / small {num_states("small")} states x {ACTION_DIM} actions; '
          f'n-step Q-learning checked)')
