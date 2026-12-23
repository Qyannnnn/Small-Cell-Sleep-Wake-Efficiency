"""Testing of trained models and of the Always ACTIVE baseline (report Section 3.8).

The trained agents do not learn. DDQN and Q-learning take the highest-value action; PPO takes its most likely
action, or samples from its policy with --sample-actions (used for the final tests).
The baseline is a FixedActionAgent that always chooses ACTIVE. Both run through the same EpisodeRunner as training,
on the same list of test episodes (simulator seed + load per episode), so every method meets identical traffic.
"""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .agents import FixedActionAgent, load_agent
from .recorder import RunRecorder
from .reward import RewardFunction
from .runner import EpisodeRunner, EpisodeSpec
from .simulator import Ns3Simulator


# =====================================================================================================================
# 1. Test plans: which episodes to run
# =====================================================================================================================

def fixed_load_plan(load, episodes, base_seed):
    """`episodes` test episodes at one load; episode k uses simulator seed base_seed + k."""
    return [EpisodeSpec(k, base_seed + k, float(load)) for k in range(episodes)]


def trace_plan(path, base_seed, n_sbs, rows=None):
    """One episode per row of a load trace CSV: SBS i gets the load of column sbs<i> (a trace may have
    more columns; the first n_sbs are used)."""
    with open(path) as f:
        table = list(csv.DictReader(f))
    if rows:
        a, b = rows.split(':')
        table = table[int(a or 0):int(b) if b else None]
    return [EpisodeSpec(k, base_seed + k, float(r['mean_load']), [r[f'sbs{i}'] for i in range(n_sbs)], r)
            for k, r in enumerate(table)]


def load_trained_agents(checkpoint_dir, n_agents, episode=None):
    """agent-<i>.pt (final) or agent-<i>-epNNNN.pt (a kept checkpoint) for every SBS."""
    name = (lambda i: f'agent-{i}.pt') if episode is None else (lambda i: f'agent-{i}-ep{episode:04d}.pt')
    return [load_agent(Path(checkpoint_dir) / name(i)) for i in range(n_agents)]


# =====================================================================================================================
# 2. The evaluator
# =====================================================================================================================

class Evaluator:

    def __init__(self, network, out, weights, seed, sample_actions=False):
        self.network, self.out, self.seed = network, out, seed
        self.reward_fn = RewardFunction(weights, network.r_ref_mbps, network.qos_penalty,
                                        packet_bytes=network.packet_size_bytes)
        self.sample_actions = sample_actions      # PPO only: sample the policy instead of its most likely action
        out.mkdir(parents=True, exist_ok=False)

    def run(self, agents, plan, info=None):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        config = dict(network=self.network.__dict__, seed=self.seed, sample_actions=self.sample_actions,
                      agents=[a.algo for a in agents], episodes=len(plan), output=str(self.out), **(info or {}))
        (self.out / 'config.json').write_text(json.dumps(config, indent=2, default=str))

        recorder = RunRecorder(self.out, log_transitions=False, packet_bytes=self.network.packet_size_bytes)
        sim = Ns3Simulator(self.network)
        runner = EpisodeRunner(sim, self.reward_fn, recorder, self.out)

        def choose_action(i, agent, state, mask, step):
            agent.epsilon = 0.0
            return agent.select_action(state, mask, explore=self.sample_actions and agent.algo == 'ppo')

        summary, error, started, global_step = [], None, time.monotonic(), 0
        try:
            for spec in plan:
                result, global_step = runner.run(agents, spec, global_step, choose_action, learn=False)
                summary.append(result.summary)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            sim.kill()
            ok = error is None and len(summary) == len(plan)
            recorder.write_json('summary.json', dict(status='PASS' if ok else 'PARTIAL', error=error,
                                                     global_steps=global_step, episodes=summary,
                                                     wall_seconds=time.monotonic() - started))
            recorder.close()
        return ok


def baseline_agents(n_agents, action=0):
    """Always ACTIVE (action 0) on every SBS."""
    return [FixedActionAgent(action) for _ in range(n_agents)]
