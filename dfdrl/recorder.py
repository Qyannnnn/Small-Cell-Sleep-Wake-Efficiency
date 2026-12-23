"""Everything a run writes, in one place. The file names and columns are the ones the analysis and graph scripts read.

    steps.csv            one row per SBS per 1 ms step (action, reward and its five parts, metrics)
    episodes.csv         one row per SBS per episode (totals: energy, packets, drop, delay, actions)
    transitions.jsonl    every raw step (state, mask, terms, next state), for checking a run
    fedavg.jsonl         one line per FedAvg round
    episode-persistence.jsonl   fingerprints of every agent at the start and end of each episode
    config.json, summary.json
"""
import csv
import hashlib
import json

import numpy as np
import torch

from .reward import NAMES as REWARD_NAMES

STEP_FIELDS = ['episode', 'step', 'global_step', 'agent', 'action', 'reward', 'energy', 'throughput',
               'loss_component', 'delay', 'switching', 'epsilon', 'loss', 'replay_size', 'optimizer_updates',
               'sinr_db', 'sinr_samples', 'delivered_packets', 'arrivals', 'drops', 'waiting', 'power_w',
               'queue_start', 'delivered_delay_sum_s', 'waiting_age_sum_s', 'transition_s', 'sbs_buffer',
               'switch_initiated', 'overflow', 'expiry', 'served_sinr_db', 'served_ues',
               'r_energy', 'r_throughput', 'r_loss', 'r_delay', 'r_switching', 'r_qos']
EPISODE_FIELDS = ['episode', 'slot', 'time', 'sbs_load', 'seed', 'load', 'agent', 'steps', 'mean_reward',
                  'mean_ddqn_loss', 'epsilon_start', 'epsilon_end', 'modeled_energy_j', 'delivered_packets',
                  'throughput_mbps', 'dropped_packets', 'packet_loss_fraction', 'mean_delivered_delay_ms',
                  'action_active', 'action_sm1', 'action_sm2', 'action_sm3', 'optimizer_updates_start',
                  'optimizer_updates_end', 'replay_start', 'replay_end']
LOGS = {'steps': 'steps.csv', 'episodes': 'episodes.csv', 'transitions': 'transitions.jsonl',
        'fedavg': 'fedavg.jsonl', 'persistence': 'episode-persistence.jsonl'}


# =====================================================================================================================
# 1. Per-episode totals of one SBS
# =====================================================================================================================

class EpisodeStats:

    def __init__(self, n_agents):
        self.reward = np.zeros(n_agents)
        self.losses = [[] for _ in range(n_agents)]
        self.energy_j = np.zeros(n_agents)
        self.delivered = np.zeros(n_agents, dtype=int)
        self.drops = np.zeros(n_agents, dtype=int)
        self.arrivals = np.zeros(n_agents, dtype=int)
        self.delay_sum_s = np.zeros(n_agents)
        self.actions = np.zeros((n_agents, 4), dtype=int)

    def add(self, i, action, reward, loss, metrics):
        self.reward[i] += reward
        if loss is not None:
            self.losses[i].append(loss)
        self.energy_j[i] += metrics['power_w'] * .001
        self.delivered[i] += metrics['delivered_packets']
        self.drops[i] += metrics['drops']
        self.arrivals[i] += metrics['arrivals']
        self.delay_sum_s[i] += metrics['delivered_delay_sum_s']
        self.actions[i, action] += 1

    def all_losses(self):
        return [x for agent in self.losses for x in agent]


# =====================================================================================================================
# 2. Fingerprint of an agent (detects an agent silently reset between episodes)
# =====================================================================================================================

def fingerprint(agent):
    def digest(value):
        h = hashlib.sha256()

        def visit(x):
            if torch.is_tensor(x):
                h.update(str((tuple(x.shape), str(x.dtype))).encode())
                h.update(x.detach().cpu().numpy().tobytes())
            elif isinstance(x, np.ndarray):
                h.update(str((x.shape, str(x.dtype))).encode())
                h.update(x.tobytes())
            elif isinstance(x, dict):
                for key in sorted(x, key=str):
                    visit(key)
                    visit(x[key])
            elif isinstance(x, (list, tuple)):
                for item in x:
                    visit(item)
            else:
                h.update(repr(x).encode())
        visit(value)
        return h.hexdigest()

    return dict(updates=agent.training_steps, replay_size=len(agent.replay_buffer), epsilon=agent.epsilon,
                online_sha256=digest(agent.online_network.state_dict()) if hasattr(agent, 'online_network') else '',
                replay_sha256=digest(list(agent.replay_buffer.buffer)) if hasattr(agent.replay_buffer, 'buffer') else '')


# =====================================================================================================================
# 3. The writer
# =====================================================================================================================

class RunRecorder:

    def __init__(self, out, log_transitions=True, resume_bytes=None, packet_bytes=1200):
        """Open the log files: new files with headers, or (resume) the old files cut back to their saved length."""
        self.out = out
        self.packet_bits = packet_bytes * 8
        self.log_transitions = log_transitions
        if resume_bytes is None:
            self.files = {k: (out / f).open('w') for k, f in LOGS.items()}
        else:
            self.files = {}
            for k, f in LOGS.items():
                fh = (out / f).open('r+')
                fh.truncate(resume_bytes[k])
                fh.seek(0, 2)
                self.files[k] = fh
        self.steps = csv.DictWriter(self.files['steps'], fieldnames=STEP_FIELDS, extrasaction='ignore')
        self.episodes = csv.DictWriter(self.files['episodes'], fieldnames=EPISODE_FIELDS, extrasaction='ignore')
        if resume_bytes is None:
            self.steps.writeheader()
            self.episodes.writeheader()

    def write_json(self, name, data):
        (self.out / name).write_text(json.dumps(data, indent=2))

    def step(self, episode, step, global_step, i, agent, obs_before, action, obs_after, reward, parts, loss):
        t, metrics = obs_after.terms[i], obs_after.metrics[i]
        if self.log_transitions:
            self.files['transitions'].write(json.dumps(dict(
                episode=episode, step=step, agent=i, state=obs_before.states[i].tolist(), action=int(action),
                mask=obs_before.masks[i].tolist(), components=dict(zip(REWARD_NAMES, map(float, t))), reward=reward,
                next_state=obs_after.states[i].tolist(), next_mask=obs_after.masks[i].tolist(), done=obs_after.done,
                metrics=metrics, modeled_energy_j=float(metrics['power_w']) * .001, training_loss=loss,
                optimizer_updates=agent.training_steps)) + '\n')
        self.steps.writerow(dict(
            episode=episode, step=step, global_step=global_step, agent=i, action=action, reward=reward,
            energy=t[0], throughput=t[1], loss_component=t[2], delay=t[3], switching=t[4], epsilon=agent.epsilon,
            loss='' if loss is None else loss, replay_size=len(agent.replay_buffer),
            optimizer_updates=agent.training_steps, **metrics,
            **{f'r_{n}': v for n, v in zip(REWARD_NAMES, parts)}))

    def episode(self, episode, seed, load, stats, steps, agents, start_prints, epsilon_start, row=None):
        for i, a in enumerate(agents):
            d = int(stats.delivered[i])
            self.episodes.writerow(dict(
                episode=episode, slot=row['slot'] if row else '', time=row['time'] if row else '',
                sbs_load=row[f'sbs{i}'] if row else '', seed=seed, load=load, agent=i, steps=steps,
                mean_reward=float(stats.reward[i] / steps),
                mean_ddqn_loss=float(np.mean(stats.losses[i])) if stats.losses[i] else '',
                epsilon_start=epsilon_start[i], epsilon_end=a.epsilon, modeled_energy_j=float(stats.energy_j[i]),
                delivered_packets=d, throughput_mbps=float(d) * self.packet_bits / (steps * .001) / 1e6,
                dropped_packets=int(stats.drops[i]),
                packet_loss_fraction=float(stats.drops[i]) / max(1, int(stats.arrivals[i])),
                mean_delivered_delay_ms=float(stats.delay_sum_s[i]) / max(1, d) * 1000,
                action_active=int(stats.actions[i, 0]), action_sm1=int(stats.actions[i, 1]),
                action_sm2=int(stats.actions[i, 2]), action_sm3=int(stats.actions[i, 3]),
                optimizer_updates_start=start_prints[i]['updates'], optimizer_updates_end=a.training_steps,
                replay_start=start_prints[i]['replay_size'], replay_end=len(a.replay_buffer)))

    def fedavg(self, record):
        self.files['fedavg'].write(json.dumps(record) + '\n')
        self.files['fedavg'].flush()

    def persistence(self, episode, start, end):
        self.files['persistence'].write(json.dumps(dict(episode=episode, start=start, end=end,
                                                        previous_episode_persisted=episode > 0)) + '\n')
        self.files['persistence'].flush()

    def flush(self):
        for f in self.files.values():
            f.flush()

    def byte_positions(self):
        self.flush()
        return {k: f.tell() for k, f in self.files.items()}

    def close(self):
        for f in self.files.values():
            f.close()
