"""One episode: the agents and the simulator exchange 128 steps of state -> action -> reward.

Training and testing use this same loop, so a tested policy meets exactly the network it was trained on. The only
differences are passed in: how an action is chosen (exploring or greedy), whether the agents learn, and what happens
after each step (FedAvg, checkpoints).

Per step (report Figure 3.1):
  1. every agent sees its SBS's state and action mask and picks a feasible action;
  2. the simulator runs 1 ms and returns the next observation;
  3. every agent gets its reward (real units, RewardFunction); when learning, it stores the step and trains;
  4. after_step(global_step) runs once (the trainer does FedAvg there).
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .recorder import EpisodeStats, fingerprint


# =====================================================================================================================
# 1. What one episode runs and what it returns
# =====================================================================================================================

@dataclass
class EpisodeSpec:
    """What one episode runs: simulator seed, traffic load, and optionally per-SBS loads (load trace rows)."""
    episode: int
    seed: int
    load: float
    sbs_loads: list = None
    row: dict = None          # test-set / trace row (slot, time, per-SBS loads) for the logs
    warmup: bool = False      # every SBS kept ACTIVE (training warm-up)


@dataclass
class EpisodeResult:
    steps: int
    stats: EpisodeStats
    last: object              # last Observation
    summary: dict = field(default_factory=dict)


# =====================================================================================================================
# 2. The episode loop
# =====================================================================================================================

class EpisodeRunner:

    def __init__(self, simulator, reward_fn, recorder, out, learn_reward_scale=1.0, max_wall_seconds=None):
        self.sim = simulator
        self.reward_fn = reward_fn
        self.recorder = recorder
        self.out = out
        self.learn_reward_scale = learn_reward_scale
        self.max_wall_seconds = max_wall_seconds
        self.started = time.monotonic()
        self.previous_end = None      # agent fingerprints after the previous episode

    def run(self, agents, spec: EpisodeSpec, global_step, choose_action, learn, after_step=None, epsilon_start=None):
        """Run one episode. choose_action(i, agent, state, mask, global_step) -> action; epsilon_start = the
        exploration rate at the start of the episode (for the logs). Returns (result, global_step)."""
        start_prints = [fingerprint(a) for a in agents]
        if self.previous_end is not None and start_prints != self.previous_end:
            raise RuntimeError('agent state reset between episodes')
        stats = EpisodeStats(len(agents))
        self.reward_fn.reset()
        obs = self.sim.start(spec.seed, spec.load, self.out, spec.episode, spec.sbs_loads)
        epsilon_start = epsilon_start or [0.0] * len(agents)
        n_sbs = self.sim.network.sbs
        truncated = None

        for step in range(self.sim.network.steps):
            if self.max_wall_seconds and time.monotonic() - self.started > self.max_wall_seconds:
                raise TimeoutError('training wall budget reached')

            # 1. actions
            actions = [0] * n_sbs
            for i, a in enumerate(agents):
                actions[i] = choose_action(i, a, obs.states[i], obs.masks[i], global_step)

            # 2. one millisecond of the network. A rare ns-3 crash (about 0.05% of episodes) ends the episode early:
            #    the steps before it are kept and the summary records where it stopped (truncated_at_step).
            try:
                nxt = self.sim.step(actions)
            except RuntimeError as exc:
                if step == 0:
                    raise
                truncated = f'step {step}: {exc}'
                break
            global_step += 1

            # 3. rewards, learning and logs
            for i, a in enumerate(agents):
                parts = self.reward_fn.parts(nxt.terms[i], nxt.metrics[i], i)
                reward = float(sum(parts))
                loss = None
                if learn:
                    a.store_transition(obs.states[i], actions[i], reward * self.learn_reward_scale, nxt.states[i],
                                       nxt.done, obs.masks[i], nxt.masks[i])
                    loss = a.train_step()
                    if loss is not None and not math.isfinite(loss):
                        raise ValueError('non-finite training loss')
                stats.add(i, actions[i], reward, loss, nxt.metrics[i])
                self.recorder.step(spec.episode, step + 1, global_step, i, a, obs, actions[i], nxt, reward, parts, loss)

            # 4. FedAvg, checkpoints, progress line
            if after_step:
                after_step(global_step)
            if global_step % 100 == 0:
                self.recorder.files['steps'].flush()
                print(f'step={global_step} updates={[a.training_steps for a in agents]} '
                      f'reward={stats.reward.tolist()}', flush=True)
            obs = nxt
            if nxt.done:
                break

        if truncated:
            self.sim.kill()
            steps = step                      # steps completed before the crash
            if learn:
                for a in agents:
                    a.end_episode_truncated()
            print(f'episode {spec.episode} truncated by a simulator crash at {truncated}', flush=True)
        else:
            self.sim.finish()
            steps = step + 1
        self.previous_end = [fingerprint(a) for a in agents]
        self.recorder.persistence(spec.episode, start_prints, self.previous_end)
        self.recorder.episode(spec.episode, spec.seed, spec.load, stats, steps, agents, start_prints, epsilon_start,
                              spec.row)
        self.recorder.flush()
        losses = stats.all_losses()
        summary = dict(episode=spec.episode, warmup=spec.warmup, load=spec.load, steps=steps,
                       rewards=stats.reward.tolist(), mean_loss=float(np.mean(losses)) if losses else None,
                       simulation_totals=obs.raw.get('totals'), mbs=obs.raw.get('mbs', {}),
                       sbs_metrics=obs.raw.get('metrics', []), truncated_at_step=truncated)
        return EpisodeResult(steps, stats, obs, summary), global_step
