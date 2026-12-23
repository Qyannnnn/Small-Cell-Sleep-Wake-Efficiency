"""Training of the five SBS agents (report Algorithms 3.1-3.3 and Section 3.6).

Each episode draws a traffic load, starts a new simulator run and lets the agents act and learn for 128 steps.
Every 2,000 training steps (counted over the whole run) the FedAvg server averages the agents' models.
Exploration: epsilon falls linearly from 1 to 0.05 (DDQN, Q-learning); PPO explores by sampling its policy.
The first warm-up episodes keep every SBS ACTIVE while the agents already learn (DDQN, Q-learning).

Outputs (in the run folder): the logs of RunRecorder, agent-<i>.pt (final models), agent-<i>-epNNNN.pt (models every
checkpoint_every episodes, for the checkpoint choice), agent-<i>-latest.pt, and resume.pt (every resume_every
episodes and after the last one), so a crash or restart continues from the last resume point, and a finished run
can be trained for more episodes without starting again.
"""
import json
import math
import os
import random
import time

import numpy as np
import torch

from .agents import make_agent
from .config import TrainConfig
from .federated import FedAvgServer
from .recorder import RunRecorder
from .reward import RewardFunction
from .runner import EpisodeRunner, EpisodeSpec
from .schedules import LinearEpsilon
from .simulator import Ns3Simulator


# =====================================================================================================================
# 1. Helper
# =====================================================================================================================

def flat_parameters(agent):
    return torch.cat([p.detach().flatten() for p in agent.online_network.parameters()]).clone()


# =====================================================================================================================
# 2. The trainer
# =====================================================================================================================

class Trainer:

    def __init__(self, network, train: TrainConfig, out, resume=False, max_wall_seconds=None):
        self.network, self.train, self.out = network, train, out
        self.resume_path = out / 'resume.pt'
        self.max_wall_seconds = max_wall_seconds
        out.mkdir(parents=True, exist_ok=resume)
        self.saved = torch.load(self.resume_path, map_location='cpu', weights_only=False) \
            if resume and self.resume_path.exists() else None

    # ---- setup ----

    def build_agents(self):
        """One agent per SBS. Federated agents start from the same model, as in standard FedAvg."""
        t, hyper = self.train, dict(self.train.hyper)
        if t.algo == 'ppo':
            hyper.setdefault('initial_active_prob', t.explore_active_prob)
            hyper.setdefault('anneal_updates', math.ceil(t.episodes * self.network.steps /
                                                         hyper.get('rollout_length', 500)))
        else:
            hyper.setdefault('explore_active_prob', t.explore_active_prob)
            # DDQN / Q-learning learning-rate decay runs over the whole training run (one update per step).
            hyper.setdefault('anneal_updates', t.episodes * self.network.steps)
        agents = [make_agent(t.algo, **hyper) for _ in range(self.network.sbs)]
        if t.federated and t.fed_same_init and len(agents) > 1:
            for a in agents[1:]:
                a.online_network.load_state_dict(agents[0].online_network.state_dict())
                if a.target_network is not a.online_network:
                    a.target_network.load_state_dict(agents[0].target_network.state_dict())
        return agents

    def checkpoint(self, agent, **meta):
        return dict(algo=agent.algo, agent_config=agent.config, **agent.model_state(),
                    updates=agent.training_steps, seed=self.train.seed, config=self.config, **meta)

    # ---- the training run ----

    def run(self):
        t, net, out = self.train, self.network, self.out
        random.seed(t.seed)
        np.random.seed(t.seed)
        torch.manual_seed(t.seed)
        torch.set_num_threads(1)

        agents = self.build_agents()
        warmup_episodes = 0 if t.algo == 'ppo' else t.warmup_active_episodes   # PPO is on-policy: no forced actions
        epsilon = LinearEpsilon(t.epsilon_horizon, warmup_episodes * net.steps)
        fedavg = FedAvgServer(t.fedavg_interval if t.federated else 0)
        reward_fn = RewardFunction(t.weights, net.r_ref_mbps, net.qos_penalty, packet_bytes=net.packet_size_bytes)
        self.config = dict(network=net.__dict__, train=t.as_dict(), agent_config=agents[0].config,
                           algo=t.algo, seed=t.seed, output=str(out), torch_version=str(torch.__version__))
        (out / 'config.json').write_text(json.dumps(self.config, indent=2, default=str))

        # Fresh start, or continue from resume.pt (agents, counters, random-number state, log lengths).
        if self.saved is None:
            initial = [flat_parameters(a) for a in agents]
            start_ep, global_step, summary, previous_end = 0, 0, [], None
            recorder = RunRecorder(out, t.log_transitions, packet_bytes=net.packet_size_bytes)
        else:
            s = self.saved
            agents, initial, start_ep, global_step = s['agents'], s['initial'], s['next_episode'], s['global_step']
            summary, previous_end, fedavg.rounds = s['summary'], s['previous_end'], s['fed_rounds']
            random.setstate(s['python_rng'])
            np.random.set_state(s['numpy_rng'])
            torch.set_rng_state(s['torch_rng'])
            recorder = RunRecorder(out, t.log_transitions, resume_bytes=s['log_bytes'],
                                   packet_bytes=net.packet_size_bytes)
            print(f'resumed from {self.resume_path}: episode {start_ep}, global step {global_step}', flush=True)

        sim = Ns3Simulator(net)
        runner = EpisodeRunner(sim, reward_fn, recorder, out, t.learn_reward_scale, self.max_wall_seconds)
        runner.previous_end = previous_end
        started, error, ep = time.monotonic(), None, start_ep

        def choose_action(i, agent, state, mask, step):
            if agent.algo != 'ppo':
                agent.epsilon = epsilon(step)
            if warmup:
                if not mask[0]:
                    raise ValueError('ACTIVE masked during warm-up')
                return 0
            return agent.select_action(state, mask)

        def after_step(step):
            if fedavg.due(step, len(agents)):
                recorder.fedavg(fedavg.aggregate(agents, step))
            if step % 1000 == 0:
                for i, a in enumerate(agents):
                    torch.save(self.checkpoint(a), out / f'agent-{i}-latest.pt')

        try:
            for ep in range(start_ep, t.episodes):
                load = float(np.random.uniform(t.load_low, t.load_high))
                warmup = ep < warmup_episodes
                spec = EpisodeSpec(ep, t.seed + ep, load, warmup=warmup)
                result, global_step = runner.run(agents, spec, global_step, choose_action, learn=True,
                                                 after_step=after_step,
                                                 epsilon_start=[epsilon(global_step)] * len(agents))
                summary.append(result.summary)

                # Model checkpoint (kept, ep0050 = after 50 episodes) and resume point (overwritten).
                if t.checkpoint_every and (ep + 1) % t.checkpoint_every == 0:
                    for i, a in enumerate(agents):
                        torch.save(self.checkpoint(a, episode=ep + 1, global_step=global_step),
                                   out / f'agent-{i}-ep{ep + 1:04d}.pt')
                # The resume point is also kept after the LAST episode, so a finished run can be extended later
                # (train.py --resume --episodes <more>) instead of being trained again from the start.
                if t.resume_every and ((ep + 1) % t.resume_every == 0 or ep + 1 == t.episodes):
                    state = dict(agents=agents, initial=initial, next_episode=ep + 1, global_step=global_step,
                                 summary=summary, previous_end=runner.previous_end, fed_rounds=fedavg.rounds,
                                 python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                                 torch_rng=torch.get_rng_state(), log_bytes=recorder.byte_positions())
                    torch.save(state, out / 'resume.pt.tmp')
                    os.replace(out / 'resume.pt.tmp', self.resume_path)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            sim.kill()
            evidence = []
            for i, a in enumerate(agents):
                torch.save(self.checkpoint(a, episode=len(summary), global_step=global_step, epsilon=a.epsilon),
                           out / f'agent-{i}.pt')
                evidence.append(dict(agent=i, optimizer_updates=a.training_steps, replay_size=len(a.replay_buffer),
                                     parameter_l1_change=float((flat_parameters(a) - initial[i]).abs().sum()),
                                     checkpoint=str(out / f'agent-{i}.pt')))
            ok = error is None and len(summary) == t.episodes and all(a.training_steps > 0 for a in agents)
            result = dict(status='PASS' if ok else 'PARTIAL', error=error, global_steps=global_step,
                          fedavg_rounds=fedavg.rounds, episodes=summary, agents=evidence,
                          wall_seconds=time.monotonic() - started,
                          resumed_from_episode=start_ep if self.saved else None)
            recorder.write_json('summary.json', result)
            recorder.close()
        return result
