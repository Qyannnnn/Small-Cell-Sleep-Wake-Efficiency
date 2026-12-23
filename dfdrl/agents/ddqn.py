"""Double Deep Q-Network agent with an action mask (report Section 3.5.2, Algorithm 3.1).

The Q-network estimates the long-term reward of each action. Double DQN (van Hasselt et al., 2016): the online
network chooses the best next action, the target network values it, which avoids over-estimation. Infeasible actions
(mask 0) get value -inf, so they are never chosen, now or in the target.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..simulator import ACTION_DIM, STATE_DIM
from .base import epsilon_greedy
from .neural import NeuralAgent


# =====================================================================================================================
# 1. Network and replay memory
# =====================================================================================================================

class QNetwork(nn.Module):
    """10 state inputs -> two hidden layers (ReLU) -> one value per action."""

    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=(64, 64)):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_dim, hidden[0]), nn.ReLU(),
                                     nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                                     nn.Linear(hidden[1], action_dim))

    def forward(self, state):
        return self.network(state)


class ReplayBuffer:
    """The most recent transitions; training batches are drawn from it at random."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        self.buffer.append((np.asarray(state, dtype=np.float32), int(action), float(reward),
                            np.asarray(next_state, dtype=np.float32), bool(done),
                            np.asarray(action_mask, dtype=np.float32), np.asarray(next_action_mask, dtype=np.float32)))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, masks, next_masks = zip(*batch)
        return (np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.int64),
                np.asarray(rewards, dtype=np.float32), np.asarray(next_states, dtype=np.float32),
                np.asarray(dones, dtype=np.float32), np.asarray(masks, dtype=np.float32),
                np.asarray(next_masks, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


# =====================================================================================================================
# 2. The agent
# =====================================================================================================================

class DDQNAgent(NeuralAgent):
    algo = 'ddqn'

    def __init__(self, learning_rate=5e-4, gamma=0.99, batch_size=64, replay_capacity=25_000, target_sync=500,
                 explore_active_prob=0.5, hidden=(64, 64), n_step=16, loss='huber', lr_final_fraction=1.0,
                 anneal_updates=0):
        super().__init__()
        self.config = dict(learning_rate=learning_rate, gamma=gamma, batch_size=batch_size,
                           replay_capacity=replay_capacity, target_sync=target_sync,
                           explore_active_prob=explore_active_prob, hidden=list(hidden), n_step=n_step, loss=loss,
                           lr_final_fraction=lr_final_fraction, anneal_updates=anneal_updates)

        # Learning-rate decay: linear from learning_rate to learning_rate x lr_final_fraction over anneal_updates
        # updates, so late updates are small and the policy settles [29]. 1.0 or 0 updates = constant learning rate.
        self.base_lr, self.lr_final_fraction, self.anneal_updates = learning_rate, lr_final_fraction, anneal_updates
        self.gamma, self.batch_size, self.target_sync = gamma, batch_size, target_sync
        self.explore_active_prob = explore_active_prob

        # Loss: Huber (squared for small TD errors, linear for large ones) or mean squared error.
        self.loss = loss

        # n-step return: a stored transition carries the discounted sum of the next n rewards and bootstraps from
        # the state n steps later, so a late result (packets expiring ~50 ms after a sleep) reaches its decision
        # quickly. The reward itself is unchanged; n = 1 is plain DDQN.
        self.n_step = int(n_step)
        self.nstep_queue = deque()

        self.online_network = QNetwork(STATE_DIM, ACTION_DIM, hidden)
        self.target_network = QNetwork(STATE_DIM, ACTION_DIM, hidden)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(replay_capacity)

    # ---- acting ----

    def select_action(self, state, action_mask, explore=True):
        def best(mask):
            with torch.no_grad():
                q = self.online_network(torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)).squeeze(0)
            return int(torch.argmax(q.masked_fill(~torch.as_tensor(mask), float('-inf'))).item())
        return epsilon_greedy(best, action_mask, self.epsilon, self.explore_active_prob, explore)

    # ---- remembering (n-step window) ----

    def store_transition(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        if self.n_step == 1:
            self.replay_buffer.store(state, action, reward, next_state, done, action_mask, next_action_mask)
            return
        # A full window of n steps stores its oldest step; at the end of an episode every remaining step is stored
        # with its shorter (terminal) return, so non-terminal transitions always bootstrap with gamma^n.
        self.nstep_queue.append((state, action, reward, next_state, done, action_mask, next_action_mask))
        if len(self.nstep_queue) == self.n_step:
            self._store_oldest()
        if done:
            while self.nstep_queue:
                self._store_oldest()

    def _store_oldest(self):
        ret = sum((self.gamma ** k) * item[2] for k, item in enumerate(self.nstep_queue))
        state, action, _, _, _, action_mask, _ = self.nstep_queue[0]
        _, _, _, next_state, done, _, next_action_mask = self.nstep_queue[-1]
        self.replay_buffer.store(state, action, ret, next_state, done, action_mask, next_action_mask)
        self.nstep_queue.popleft()

    # ---- learning: one Double-DQN update on a random batch ----

    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones, _, next_masks = self.replay_buffer.sample(self.batch_size)
        s = torch.as_tensor(states, dtype=torch.float32)
        a = torch.as_tensor(actions, dtype=torch.long).unsqueeze(1)
        r = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
        s2 = torch.as_tensor(next_states, dtype=torch.float32)
        d = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)
        m2 = torch.as_tensor(next_masks, dtype=torch.bool)

        current_q = self.online_network(s).gather(1, a)
        with torch.no_grad():
            # Online network chooses the best feasible next action, target network values it.
            next_actions = self.online_network(s2).masked_fill(~m2, float('-inf')).argmax(dim=1, keepdim=True)
            next_q = self.target_network(s2).gather(1, next_actions)
            # The episode end does not bootstrap; with n-step returns the bootstrap state is n steps ahead.
            targets = r + (self.gamma ** self.n_step) * (1.0 - d) * next_q

        if self.loss == 'huber':
            loss = nn.functional.smooth_l1_loss(current_q, targets)
        else:
            loss = nn.functional.mse_loss(current_q, targets)
        self._set_learning_rate()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.training_steps += 1

        # Copy the online network into the target network every target_sync updates.
        if self.training_steps % self.target_sync == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        return float(loss.item())

    def _set_learning_rate(self):
        if self.anneal_updates <= 0 or self.lr_final_fraction == 1.0:
            return
        progress = min(1.0, self.training_steps / self.anneal_updates)
        for group in self.optimizer.param_groups:
            group['lr'] = self.base_lr * (1 - progress * (1 - self.lr_final_fraction))

    def sample_count(self):
        return len(self.replay_buffer)
