"""Proximal Policy Optimisation agent with an action mask (report Section 3.5.3, Algorithm 3.2).

PPO (Schulman et al., 2017) learns a policy (actor: probability of each action) and a value estimate (critic).
After every rollout of steps it improves the policy with a clipped objective, so one update cannot move the policy
too far. Advantages use GAE (Schulman et al., 2016). Infeasible actions get logit -inf, so their probability is 0.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..simulator import ACTION_DIM, STATE_DIM
from .neural import NeuralAgent


# =====================================================================================================================
# 1. Network
# =====================================================================================================================

class ActorCritic(nn.Module):
    """Two separate networks (tanh): actor -> 4 action logits, critic -> 1 state value."""

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=(64, 64)):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, hidden[0]), nn.Tanh(), nn.Linear(hidden[0], hidden[1]),
                                   nn.Tanh(), nn.Linear(hidden[1], action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, hidden[0]), nn.Tanh(), nn.Linear(hidden[0], hidden[1]),
                                    nn.Tanh(), nn.Linear(hidden[1], 1))

    def forward(self, state, mask):
        logits = self.actor(state).masked_fill(~mask, float('-inf'))
        return torch.distributions.Categorical(logits=logits), self.critic(state).squeeze(-1)


class Rollout:
    """Steps collected since the last policy update (PPO learns only from its own recent steps)."""

    def __init__(self):
        self.buffer = []

    def __len__(self):
        return len(self.buffer)


class RunningStats:
    """Running mean and variance of the returns (merged per batch), for the optional value normalisation."""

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


# =====================================================================================================================
# 2. The agent
# =====================================================================================================================

class PPOAgent(NeuralAgent):
    algo = 'ppo'

    def __init__(self, learning_rate=1e-3, gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=4, batch_size=64,
                 rollout_length=500, entropy_coef=0.01, value_coef=0.5, max_grad_norm=0.5, hidden=(64, 64),
                 initial_active_prob=0.5, lr_final_fraction=1.0, anneal_updates=0, target_kl=0.0,
                 value_norm=False, value_clip=False, bootstrap_time_limit=False):
        super().__init__()
        self.config = dict(learning_rate=learning_rate, gamma=gamma, gae_lambda=gae_lambda, clip=clip, epochs=epochs,
                           batch_size=batch_size, rollout_length=rollout_length, entropy_coef=entropy_coef,
                           value_coef=value_coef, max_grad_norm=max_grad_norm, hidden=list(hidden),
                           initial_active_prob=initial_active_prob, lr_final_fraction=lr_final_fraction,
                           anneal_updates=anneal_updates, target_kl=target_kl, value_norm=value_norm,
                           value_clip=value_clip, bootstrap_time_limit=bootstrap_time_limit)
        self.gamma, self.gae_lambda, self.clip = gamma, gae_lambda, clip
        self.epochs, self.batch_size, self.rollout_length = epochs, batch_size, rollout_length
        self.entropy_coef, self.value_coef, self.max_grad_norm = entropy_coef, value_coef, max_grad_norm

        # Optional stabilisers (off = plain PPO):
        #   learning-rate anneal: linear from learning_rate to learning_rate x lr_final_fraction over anneal_updates;
        #   KL early stop: stop an update's remaining epochs once the policy moved more than 1.5 x target_kl;
        #   value normalisation: the critic learns returns scaled by their running mean and std;
        #   value clipping: the critic's prediction moves at most `clip` per update;
        #   time-limit bootstrap: an episode end (128 steps) is a time limit, not the end of the network, so the
        #   advantage still adds gamma x V(next state) there (only the GAE chain stops).
        self.base_lr, self.lr_final_fraction, self.anneal_updates = learning_rate, lr_final_fraction, anneal_updates
        self.target_kl, self.value_norm, self.value_clip = target_kl, value_norm, value_clip
        self.bootstrap_time_limit = bootstrap_time_limit
        self.return_stats = RunningStats()
        self.updates = 0
        self.kl_stops = 0

        self.online_network = ActorCritic(hidden=hidden)
        # The first policy picks ACTIVE with probability initial_active_prob when all four actions are feasible:
        # the PPO counterpart of the ACTIVE-biased exploration of DDQN and Q-learning.
        if initial_active_prob > 0:
            with torch.no_grad():
                self.online_network.actor[-1].bias[0] += math.log(3 * initial_active_prob / (1 - initial_active_prob))
        self.target_network = self.online_network      # PPO has no target network
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = Rollout()
        self.samples = 0

    # ---- acting: sample from the policy (training) or take the most likely action (testing) ----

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
                                          np.asarray(action_mask, dtype=np.float32),
                                          np.asarray(next_action_mask, dtype=np.float32)))
        self.samples += 1

    def sample_count(self):
        return self.samples

    def end_episode_truncated(self):
        """Episode stopped early: its last stored step becomes an episode end, so GAE does not bootstrap into the next
        episode's first state."""
        if self.replay_buffer.buffer:
            last = list(self.replay_buffer.buffer[-1])
            last[4] = True
            self.replay_buffer.buffer[-1] = tuple(last)

    # ---- learning: one PPO update per full rollout ----

    def train_step(self):
        if len(self.replay_buffer) < self.rollout_length:
            return None
        self._set_learning_rate()
        states, actions, rewards, next_states, dones, masks, next_masks = map(np.asarray, zip(*self.replay_buffer.buffer))
        s = torch.as_tensor(states, dtype=torch.float32)
        a = torch.as_tensor(actions, dtype=torch.long)
        m = torch.as_tensor(masks > 0.5)

        # Policy and values of the rollout as it was collected.
        with torch.no_grad():
            dist, raw_values = self.online_network(s, m)
            old_logp = dist.log_prob(a)
            _, raw_next = self.online_network(torch.as_tensor(next_states, dtype=torch.float32),
                                              torch.as_tensor(next_masks > 0.5))
            values, next_values = self._value(raw_values), self._value(raw_next)

        # GAE advantages. The episode end always stops the GAE chain (the next stored step belongs to another
        # episode). Default: it also stops bootstrapping (V = 0 after the end); with bootstrap_time_limit the
        # one-step target keeps gamma x V(next state), because the episode only ends by its time limit.
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32)
        dones_t = torch.as_tensor(dones, dtype=torch.float32)
        chain = 1 - dones_t
        boot = torch.ones_like(dones_t) if self.bootstrap_time_limit else chain
        deltas = rewards_t + self.gamma * boot * next_values - values
        adv = torch.zeros_like(deltas)
        running = 0.0
        for t in reversed(range(len(deltas))):
            running = deltas[t] + self.gamma * self.gae_lambda * chain[t] * running
            adv[t] = running
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Critic targets: the returns (optionally scaled by their running mean and std).
        if self.value_norm:
            self.return_stats.update(returns.numpy())
            mean, std = self.return_stats.mean, self.return_stats.std
            targets, old_v = (returns - mean) / std, (values - mean) / std
        else:
            targets, old_v = returns, values

        # Several epochs of minibatch updates with the clipped objective.
        losses, n, stop = [], len(deltas), False
        for _ in range(self.epochs):
            for idx in torch.randperm(n).split(self.batch_size):
                dist, v = self.online_network(s[idx], m[idx])
                logp = dist.log_prob(a[idx])
                ratio = (logp - old_logp[idx]).exp()
                if self.target_kl > 0:
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1) - (logp - old_logp[idx])).mean())
                    if approx_kl > 1.5 * self.target_kl:
                        stop = True
                        self.kl_stops += 1
                        break
                policy_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                if self.value_clip:
                    v_clipped = old_v[idx] + (v - old_v[idx]).clamp(-self.clip, self.clip)
                    value_loss = torch.max((v - targets[idx]) ** 2, (v_clipped - targets[idx]) ** 2).mean()
                else:
                    value_loss = nn.functional.mse_loss(v, targets[idx])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * dist.entropy().mean()
                self.optimizer.zero_grad()
                loss.backward()
                # Actor and critic are clipped separately, so large value gradients do not shrink the policy step.
                nn.utils.clip_grad_norm_(self.online_network.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.online_network.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.training_steps += 1
                losses.append(float(loss.item()))
            if stop:
                break
        self.replay_buffer.buffer.clear()
        self.updates += 1
        return float(np.mean(losses)) if losses else 0.0

    def _set_learning_rate(self):
        if self.anneal_updates <= 0 or self.lr_final_fraction == 1.0:
            return
        progress = min(1.0, self.updates / self.anneal_updates)
        for group in self.optimizer.param_groups:
            group['lr'] = self.base_lr * (1 - progress * (1 - self.lr_final_fraction))

    def _value(self, raw):
        """Critic output -> value in reward units (undo the value normalisation when it is on)."""
        return raw * self.return_stats.std + self.return_stats.mean if self.value_norm else raw
