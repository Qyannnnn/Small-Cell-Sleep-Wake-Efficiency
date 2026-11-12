import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# FYP DDQN configuration
# ============================================================

# CP2 section 3.4.1 state, with the operating mode one-hot encoded:
# [traffic, buffer, SINR, ACTIVE, SM1, SM2, SM3, dwell, transition, MBS free]
STATE_DIM = 10
STATE_TRANSITION = 8
ACTION_DIM = 4

# Initial training hyperparameters (to be tuned later).
LEARNING_RATE = 1e-3
GAMMA = 0.95
BATCH_SIZE = 64
REPLAY_CAPACITY = 25_000  # smallest value in the CP2 grid (Algorithm 3)
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
TARGET_UPDATE_INTERVAL = 200

# Actions:
# 0 = ACTIVE, 1 = SM1, 2 = SM2, 3 = SM3
#
# Action mask:
# 1 = feasible, 0 = blocked


class QNetwork(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=(64, 64)):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], action_dim)
        )

    def forward(self, state):
        return self.network(state)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done,
              action_mask, next_action_mask):
        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
            np.asarray(action_mask, dtype=np.float32),
            np.asarray(next_action_mask, dtype=np.float32)
        ))

    def sample(self, batch_size):
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} experiences from "
                f"a replay buffer containing only {len(self.buffer)}."
            )

        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, \
            action_masks, next_action_masks = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(action_masks, dtype=np.float32),
            np.asarray(next_action_masks, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


class DDQNAgent:
    def __init__(
        self,
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        target_update_interval=TARGET_UPDATE_INTERVAL,
        explore_active_prob=0.0,
        hidden=(64, 64),
        n_step=1,
        loss_type="mse"
    ):
        self.state_dim = state_dim
        # v21: TD loss, "mse" (up to v20) or "huber" (smooth L1: squared for errors below 1, linear above, so a few
        # very large TD errors cannot dominate an update).
        self.loss_type = loss_type
        # n-step returns: each stored transition carries the discounted sum of
        # the next n real rewards and bootstraps from the state n steps later,
        # so a delayed penalty (packets expiring ~50 steps after a sleep
        # decision) reaches that decision in fewer updates. 1 = plain DDQN.
        # The reward itself is unchanged.
        self.n_step = int(n_step)
        self.nstep_queue = deque()
        # Probability that an exploratory action is ACTIVE (when feasible)
        # instead of a uniform feasible action. 0 gives plain epsilon-greedy.
        self.explore_active_prob = explore_active_prob
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size

        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.target_update_interval = target_update_interval
        self.training_steps = 0

        self.online_network = QNetwork(state_dim, action_dim, hidden)
        self.target_network = QNetwork(state_dim, action_dim, hidden)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.online_network.parameters(),
            lr=learning_rate
        )

        self.replay_buffer = ReplayBuffer(replay_capacity)

    def select_action(self, state, action_mask, explore=True):
        state = np.asarray(state, dtype=np.float32)
        action_mask = np.asarray(action_mask, dtype=np.float32)

        if state.shape != (self.state_dim,):
            raise ValueError(
                f"Expected state shape ({self.state_dim},), "
                f"but received {state.shape}."
            )

        if action_mask.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action mask shape ({self.action_dim},), "
                f"but received {action_mask.shape}."
            )

        feasible_actions = np.flatnonzero(action_mask > 0.5)

        if len(feasible_actions) == 0:
            raise ValueError("Action mask contains no feasible action.")

        # Epsilon exploration, restricted to feasible actions. Random sleep
        # actions lock the SBS for up to 20 ms, so exploration can be biased
        # toward ACTIVE to also experience sustained service.
        if explore and random.random() < self.epsilon:
            if action_mask[0] > 0.5 and random.random() < self.explore_active_prob:
                return 0
            return int(random.choice(feasible_actions.tolist()))

        # Greedy selection, also restricted to feasible actions.
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.online_network(state_tensor).squeeze(0)

        mask_tensor = torch.as_tensor(action_mask, dtype=torch.bool)
        masked_q_values = q_values.masked_fill(~mask_tensor, float("-inf"))

        return int(torch.argmax(masked_q_values).item())

    def store_transition(self, state, action, reward, next_state, done,
                         action_mask, next_action_mask):
        if self.n_step == 1:
            self.replay_buffer.store(
                state,
                action,
                reward,
                next_state,
                done,
                action_mask,
                next_action_mask
            )
            return

        self.nstep_queue.append(
            (state, action, reward, next_state, done, action_mask, next_action_mask)
        )
        # A full window gives one n-step transition; at the end of an episode
        # every remaining start step is stored with its shorter (terminal)
        # return, so non-terminal stored transitions always span exactly n
        # steps and bootstrap with gamma ** n.
        if len(self.nstep_queue) == self.n_step:
            self._store_nstep()
        if done:
            while self.nstep_queue:
                self._store_nstep()

    def _store_nstep(self):
        """Store the oldest queued step with the return of the queued window."""
        ret = sum(
            (self.gamma ** k) * item[2]
            for k, item in enumerate(self.nstep_queue)
        )
        state, action, _, _, _, action_mask, _ = self.nstep_queue[0]
        _, _, _, next_state, done, _, next_action_mask = self.nstep_queue[-1]
        self.replay_buffer.store(
            state,
            action,
            ret,
            next_state,
            done,
            action_mask,
            next_action_mask
        )
        self.nstep_queue.popleft()

    def update_target_network(self):
        """Copy the current online-network parameters to the target network."""
        self.target_network.load_state_dict(self.online_network.state_dict())

    def decay_epsilon(self):
        """Reduce exploration while never going below epsilon_min."""
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def train_step(self):
        """
        Perform one masked Double-DQN learning update.

        Double-DQN rule:
          1. Online network SELECTS the best feasible next action.
          2. Target network EVALUATES that selected next action.

        Returns:
            loss value when training occurs,
            None when the replay buffer is not yet large enough.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, \
            action_masks, next_action_masks = \
            self.replay_buffer.sample(self.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32)
        actions_t = torch.as_tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32)
        dones_t = torch.as_tensor(dones, dtype=torch.float32).unsqueeze(1)
        next_masks_t = torch.as_tensor(
            next_action_masks, dtype=torch.bool
        )

        # Q_online(s, a) for the actions actually taken.
        current_q = self.online_network(states_t).gather(1, actions_t)

        with torch.no_grad():
            # DDQN selection: online network chooses the best NEXT action.
            next_online_q = self.online_network(next_states_t)

            # Block physically infeasible next actions before argmax.
            masked_next_online_q = next_online_q.masked_fill(
                ~next_masks_t,
                float("-inf")
            )

            next_actions = masked_next_online_q.argmax(
                dim=1, keepdim=True
            )

            # DDQN evaluation: target network evaluates the action selected
            # by the online network.
            next_target_q = self.target_network(
                next_states_t
            ).gather(1, next_actions)

            # Terminal states do not bootstrap into future reward. With n-step
            # returns the bootstrap state is n steps ahead (gamma ** n).
            targets = (
                rewards_t
                + (self.gamma ** self.n_step) * (1.0 - dones_t) * next_target_q
            )

        # TD loss: mean-squared error (up to v20) or Huber (v21 option).
        if getattr(self, "loss_type", "mse") == "huber":
            loss = nn.functional.smooth_l1_loss(current_q, targets)
        else:
            loss = nn.functional.mse_loss(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1

        # Periodically synchronize target <- online.
        if self.training_steps % self.target_update_interval == 0:
            self.update_target_network()

        return float(loss.item())


# ============================================================
# Standalone sanity tests
# ============================================================

if __name__ == "__main__":

    print("=== QNetwork sanity test ===")
    model = QNetwork()
    example_state = torch.tensor(
        [[0.038, 0.060, 0.550, 1, 0, 0, 0, 0.000, 0.800, 1.000]],
        dtype=torch.float32
    )

    with torch.no_grad():
        q_values = model(example_state)

    qnetwork_pass = q_values.shape == (1, ACTION_DIM)
    print("Input shape :", tuple(example_state.shape))
    print("Output shape:", tuple(q_values.shape))
    print("QNetwork:", "PASS" if qnetwork_pass else "FAIL")


    print("\n=== ReplayBuffer sanity test ===")
    replay_buffer = ReplayBuffer(capacity=10)

    for i in range(2):
        replay_buffer.store(
            [0.10 + i * 0.01, 0.20, 0.55, 1, 0, 0, 0, 0, 0, 1],
            3,
            0.25,
            [0.12 + i * 0.01, 0.24, 0.55, 1, 0, 0, 0, 0, 0.8, 1],
            False,
            [1, 1, 1, 1],
            [0, 0, 0, 1]
        )

    sample = replay_buffer.sample(2)
    states, actions, rewards, next_states, dones, \
        action_masks, next_action_masks = sample

    replay_pass = (
        states.shape == (2, STATE_DIM)
        and next_states.shape == (2, STATE_DIM)
        and action_masks.shape == (2, ACTION_DIM)
        and next_action_masks.shape == (2, ACTION_DIM)
    )

    print("Stored experiences :", len(replay_buffer))
    print("States shape       :", states.shape)
    print("Action masks shape :", action_masks.shape)
    print("ReplayBuffer:", "PASS" if replay_pass else "FAIL")


    print("\n=== DDQNAgent initialization test ===")
    agent = DDQNAgent()

    networks_match = all(
        torch.equal(p_online, p_target)
        for p_online, p_target in zip(
            agent.online_network.parameters(),
            agent.target_network.parameters()
        )
    )

    agent_pass = (
        networks_match
        and isinstance(agent.optimizer, optim.Adam)
        and agent.replay_buffer.buffer.maxlen == REPLAY_CAPACITY
    )

    print("Replay capacity        :", agent.replay_buffer.buffer.maxlen)
    print("Epsilon start          :", agent.epsilon)
    print("Online = Target at init:", networks_match)
    print("DDQNAgent:", "PASS" if agent_pass else "FAIL")


    print("\n=== Masked action-selection test ===")
    test_state = [0.20, 0.30, 0.55, 1, 0, 0, 0, 0, 0, 0.80]

    transition_mask = [0, 0, 0, 1]
    transition_choices = [
        agent.select_action(test_state, transition_mask, explore=True)
        for _ in range(100)
    ]
    transition_mask_pass = all(a == 3 for a in transition_choices)

    # Force known Q-values. Blocked SM2 has the largest Q-value.
    with torch.no_grad():
        for parameter in agent.online_network.parameters():
            parameter.zero_()
        agent.online_network.network[-1].bias.copy_(
            torch.tensor([0.90, 1.20, 4.50, 0.60])
        )

    sleep_mask = [1, 0, 0, 1]
    greedy_action = agent.select_action(
        test_state, sleep_mask, explore=False
    )
    greedy_mask_pass = greedy_action == 0
    action_selection_pass = transition_mask_pass and greedy_mask_pass

    print("100 exploration choices:", sorted(set(transition_choices)))
    print("Greedy selected action :", greedy_action, "(0 = ACTIVE)")
    print(
        "ActionSelection:",
        "PASS" if action_selection_pass else "FAIL"
    )


    print("\n=== DDQN learning test ===")

    # Use a separate small test agent so this test can train immediately.
    learning_agent = DDQNAgent(
        batch_size=8,
        replay_capacity=100,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.5,
        target_update_interval=2
    )

    # Before 8 experiences, training must wait.
    before_ready = learning_agent.train_step()
    wait_pass = before_ready is None

    # Add enough synthetic, validly shaped experiences for one batch.
    for i in range(16):
        state = [
            (i % 5) / 5.0,
            (i % 4) / 4.0,
            0.55,
            1.0, 0.0, 0.0, 0.0,
            0.0,
            0.0,
            1.0
        ]

        next_state = [
            ((i + 1) % 5) / 5.0,
            ((i + 1) % 4) / 4.0,
            0.55,
            1.0, 0.0, 0.0, 0.0,
            0.0,
            0.8,
            1.0
        ]

        learning_agent.store_transition(
            state=state,
            action=3,
            reward=0.10 + 0.01 * i,
            next_state=next_state,
            done=False,
            action_mask=[1, 1, 1, 1],
            next_action_mask=[0, 0, 0, 1]
        )

    # Keep a copy to prove the online network actually changes.
    online_before = [
        p.detach().clone()
        for p in learning_agent.online_network.parameters()
    ]

    loss1 = learning_agent.train_step()

    online_changed = any(
        not torch.equal(before, after)
        for before, after in zip(
            online_before,
            learning_agent.online_network.parameters()
        )
    )

    # After only one update, target should still be the old target because
    # target_update_interval=2.
    target_differs_after_step1 = any(
        not torch.equal(p_online, p_target)
        for p_online, p_target in zip(
            learning_agent.online_network.parameters(),
            learning_agent.target_network.parameters()
        )
    )

    # Second training step triggers target synchronization.
    loss2 = learning_agent.train_step()

    target_matches_after_step2 = all(
        torch.equal(p_online, p_target)
        for p_online, p_target in zip(
            learning_agent.online_network.parameters(),
            learning_agent.target_network.parameters()
        )
    )

    # Test epsilon decay independently.
    epsilon_before = learning_agent.epsilon
    learning_agent.decay_epsilon()
    epsilon_after = learning_agent.epsilon
    epsilon_decay_pass = (
        epsilon_after < epsilon_before
        and epsilon_after >= learning_agent.epsilon_min
    )

    learning_pass = (
        wait_pass
        and loss1 is not None
        and loss2 is not None
        and np.isfinite(loss1)
        and np.isfinite(loss2)
        and online_changed
        and target_differs_after_step1
        and target_matches_after_step2
        and learning_agent.training_steps == 2
        and epsilon_decay_pass
    )

    print("Waits for full batch        :", "PASS" if wait_pass else "FAIL")
    print("Loss after update 1         :", loss1)
    print("Loss after update 2         :", loss2)
    print("Online network changed      :", online_changed)
    print("Target differs after step 1 :", target_differs_after_step1)
    print("Target synced after step 2  :", target_matches_after_step2)
    print("Training steps              :", learning_agent.training_steps)
    print("Epsilon before decay        :", epsilon_before)
    print("Epsilon after decay         :", epsilon_after)
    print("DDQNLearning:", "PASS" if learning_pass else "FAIL")

    overall_pass = (
        qnetwork_pass
        and replay_pass
        and agent_pass
        and action_selection_pass
        and learning_pass
    )

    print("\nOVERALL:", "PASS" if overall_pass else "FAIL")


# ============================================================
# Stage 1F: Complete standalone DDQN cycle test
# ============================================================

if __name__ == "__main__":
    print("\n=== Complete standalone DDQN cycle test ===")

    cycle_agent = DDQNAgent(
        batch_size=8,
        replay_capacity=100,
        epsilon_start=0.8,
        epsilon_min=0.05,
        epsilon_decay=0.95,
        target_update_interval=5
    )

    # A small synthetic sequence that imitates what the ns-3 environment
    # will later provide: state, action mask, reward, next state, next mask.
    synthetic_steps = 24
    losses = []
    all_actions_feasible = True

    state = np.array(
        [0.20, 0.10, 0.55, 1, 0, 0, 0, 0.00, 0.00, 1.00],
        dtype=np.float32
    )

    for step in range(synthetic_steps):
        # Cycle through representative ASM masks:
        # ACTIVE steady, transition-to-SM3, SM3 dwell, SM3 dwell complete.
        phase = step % 4
        if phase == 0:
            action_mask = np.array([1, 1, 1, 1], dtype=np.float32)
            next_action_mask = np.array([0, 0, 0, 1], dtype=np.float32)
        elif phase == 1:
            action_mask = np.array([0, 0, 0, 1], dtype=np.float32)
            next_action_mask = np.array([0, 0, 0, 1], dtype=np.float32)
        elif phase == 2:
            action_mask = np.array([0, 0, 0, 1], dtype=np.float32)
            next_action_mask = np.array([1, 0, 0, 1], dtype=np.float32)
        else:
            action_mask = np.array([1, 0, 0, 1], dtype=np.float32)
            next_action_mask = np.array([1, 1, 1, 1], dtype=np.float32)

        action = cycle_agent.select_action(
            state, action_mask, explore=True
        )

        if action_mask[action] != 1:
            all_actions_feasible = False

        next_state = state.copy()
        next_state[0] = min(1.0, 0.15 + 0.02 * (step % 10))
        next_state[1] = min(1.0, 0.08 + 0.03 * (step % 8))
        next_state[STATE_TRANSITION] = 0.8 if next_action_mask[3] == 1 and next_action_mask[0] == 0 else 0.0

        # Synthetic reward only for integration testing.
        reward = 0.20 if action == 3 else 0.05
        done = (step == synthetic_steps - 1)

        cycle_agent.store_transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask
        )

        loss = cycle_agent.train_step()
        if loss is not None:
            losses.append(loss)

        cycle_agent.decay_epsilon()
        state = next_state

    cycle_pass = (
        len(cycle_agent.replay_buffer) == synthetic_steps
        and all_actions_feasible
        and len(losses) > 0
        and all(np.isfinite(loss) for loss in losses)
        and cycle_agent.training_steps > 0
        and cycle_agent.epsilon >= cycle_agent.epsilon_min
    )

    print("Synthetic environment steps :", synthetic_steps)
    print("Experiences stored          :", len(cycle_agent.replay_buffer))
    print("All actions feasible        :", all_actions_feasible)
    print("Training updates performed  :", cycle_agent.training_steps)
    print("Finite losses collected     :", len(losses))
    print("Final epsilon               :", cycle_agent.epsilon)
    print("CompleteCycle:", "PASS" if cycle_pass else "FAIL")

    if cycle_pass:
        print("\nSTAGE 1 CHECKPOINT: PASS")
        print("One-SBS standalone DDQN core is ready for environment integration.")
    else:
        print("\nSTAGE 1 CHECKPOINT: FAIL")
