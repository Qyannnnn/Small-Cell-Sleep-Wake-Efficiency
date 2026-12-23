"""What every sleep-mode agent can do.

The trainer, the evaluator and FedAvg only call the methods of Agent, so DDQN, PPO, Q-learning and the Always ACTIVE
baseline are used by exactly the same code. One agent controls one SBS.
"""
import random
from abc import ABC, abstractmethod

import numpy as np


# =====================================================================================================================
# 1. The Agent base class: what every agent must be able to do
# =====================================================================================================================

class Agent(ABC):
    algo = 'agent'

    def __init__(self):
        self.epsilon = 0.0              # exploration rate, set by the trainer each step (unused by PPO)
        self.training_steps = 0         # number of learning updates so far
        self.config = {}                # constructor arguments, saved in checkpoints to rebuild the agent

    # ---- acting and learning (called every 1 ms step) ----

    @abstractmethod
    def select_action(self, state, action_mask, explore=True):
        """Choose a feasible action (mask = 1) for this state. explore=False gives the greedy / most likely action."""

    @abstractmethod
    def store_transition(self, state, action, reward, next_state, done, action_mask, next_action_mask):
        """Remember one step of experience."""

    @abstractmethod
    def train_step(self):
        """Learn from the stored experience if enough is available; returns the loss, or None when no update ran."""

    # ---- federated learning (called by FedAvgServer) ----

    @abstractmethod
    def sample_count(self):
        """Weight of this agent in FedAvg (amount of experience)."""

    @classmethod
    @abstractmethod
    def federated_average(cls, agents):
        """Average the models of these agents in place; returns how much each agent's model changed (L1)."""

    # ---- saving ----

    @abstractmethod
    def model_state(self):
        """Everything needed to rebuild the trained policy (saved in agent-<i>.pt)."""

    @abstractmethod
    def load_model_state(self, state):
        """Restore a policy saved by model_state()."""

    def end_episode_truncated(self):
        """The episode stopped early (simulator crash): drop the n-step windows that cannot be completed, so no return
        reaches across into the next episode. PPO overrides this to mark its last stored step as an episode end."""
        queue = getattr(self, 'nstep_queue', None)
        if queue is not None:
            queue.clear()

    @property
    def memory_size(self):
        """Number of stored transitions (replay memory, rollout or waiting table updates)."""
        return len(self.replay_buffer)


# =====================================================================================================================
# 2. Shared helper: epsilon-greedy choice over the feasible actions
# =====================================================================================================================

def epsilon_greedy(values, action_mask, epsilon, explore_active_prob, explore=True):
    """With probability epsilon a random feasible action (ACTIVE with probability explore_active_prob when ACTIVE is
    feasible, because a random sleep can lock the SBS for up to 10 ms); otherwise the feasible action with the highest
    value. values is a callable so the network or table is only evaluated when the greedy action is needed."""
    mask = np.asarray(action_mask) > 0.5
    feasible = np.flatnonzero(mask)
    if len(feasible) == 0:
        raise ValueError('Action mask contains no feasible action.')
    if explore and random.random() < epsilon:
        if mask[0] and random.random() < explore_active_prob:
            return 0
        return int(random.choice(feasible.tolist()))
    return values(mask)


# =====================================================================================================================
# 3. The Always ACTIVE baseline
# =====================================================================================================================

class FixedActionAgent(Agent):
    """Baseline: every step the same action (0 = Always ACTIVE). Fails loudly if that action is ever masked."""
    algo = 'fixed'

    def __init__(self, action=0):
        super().__init__()
        self.action = int(action)
        self.replay_buffer = []

    def select_action(self, state, action_mask, explore=True):
        if not action_mask[self.action]:
            raise ValueError('fixed action masked')
        return self.action

    def store_transition(self, *args):
        pass

    def train_step(self):
        return None

    def sample_count(self):
        return 0

    @classmethod
    def federated_average(cls, agents):
        return [0.0] * len(agents)

    def model_state(self):
        return {'action': self.action}

    def load_model_state(self, state):
        self.action = int(state['action'])
