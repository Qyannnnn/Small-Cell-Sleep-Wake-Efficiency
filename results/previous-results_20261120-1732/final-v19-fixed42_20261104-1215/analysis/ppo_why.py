"""v19: why does PPO flip between "never sleeps" and "over-sleeps"? Test: is it the greedy (argmax) test?

PPO learns a probability for each action. Training SAMPLES from it; the tests take the most likely action (argmax).
If the policy is unsure (e.g. ACTIVE 45%, SM3 55%), sampling mixes waking and sleeping, but argmax always sleeps -
a small change in the probabilities between checkpoints then flips the tested behaviour completely.

For every PPO checkpoint (every 50 episodes, 5 seeds x 5 agents) this feeds the same set of real network states
(Federated DDQN test runs at loads 0.3 / 0.5 / 1.0, seed 13, so states include awake and asleep cells) and records:
  p_active   = mean probability of ACTIVE (what the sampled, training-time policy does)
  argmax_act = share of states where ACTIVE is the most likely action (what the greedy test does)
  max_prob   = mean probability of the chosen action (how sure the policy is)
Also the training episodes (sampled policy): ACTIVE share and drop. Writes analysis/ppo_why.txt, graphs/5-ppo/ppo_why.png.
Usage: python3 analysis/ppo_why.py  (from the run folder)"""
import csv, importlib.util, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT.parent.parent
spec = importlib.util.spec_from_file_location('rl_agents', CODE / 'rl-agents.py')
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)
SEEDS = ['13', '10013', '20013', '30013', '40013']
EPISODES = list(range(50, 601, 50))


# ---- the fixed set of real states ----
# Per agent (SBS), all states and masks seen in three Federated DDQN test runs (loads 0.3, 0.5, 1.0).
states = defaultdict(list)
masks = defaultdict(list)
for load in ('0.3', '0.5', '1'):
    with open(ROOT / 'evaluation' / f'fed-ddqn-seed13-l{load}' / 'transitions.jsonl') as f:
        for line in f:
            t = json.loads(line)
            states[t['agent']].append(t['state'])
            masks[t['agent']].append(t['mask'])
S = {i: torch.tensor(v, dtype=torch.float32) for i, v in states.items()}
M = {i: torch.tensor(masks[i]) > 0.5 for i in states}


# ---- one checkpoint -> p_active, argmax_act, max_prob (only states where ACTIVE is allowed) ----
def probe(path, agent):
    net = rl.ActorCritic()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['online'])
    with torch.no_grad():
        dist, _ = net(S[agent], M[agent])
    p = dist.probs
    ok = M[agent][:, 0]
    return float(p[ok, 0].mean()), float((p[ok].argmax(-1) == 0).float().mean()), float(p[ok].max(-1).values.mean())


rows = []
for s in SEEDS:
    for e in EPISODES:
        vals = [probe(ROOT / 'checkpoints' / f'fed-ppo-seed{s}' / f'agent-{i}-ep{e:04d}.pt', i) for i in range(5)]
        pa, am, mp = map(np.mean, zip(*vals))
        rows.append(dict(seed=s, episode=e, p_active=pa, argmax_active=am, max_prob=mp))


# ---- training behaviour (sampled policy): ACTIVE share and drop per 50-episode window ----
# episodes.csv has one row per SBS per episode: action_active = ACTIVE steps of 128.
train = defaultdict(lambda: defaultdict(list))
for s in SEEDS:
    for r in csv.DictReader(open(ROOT / 'training' / f'fed-ppo-seed{s}' / 'episodes.csv')):
        e = int(r['episode'])
        w = min(600, (e // 50 + 1) * 50)
        train[s][w].append((float(r['action_active']) / float(r['steps']), float(r['packet_loss_fraction'])))
for r in rows:
    t = train[r['seed']][r['episode']]
    r['train_active'] = np.mean([x[0] for x in t]) if t else np.nan
    r['train_drop_pct'] = 100 * np.mean([x[1] for x in t]) if t else np.nan

with open(ROOT / 'csv' / 'ppo_why.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


# ---- text ----
txt = ['PPO checkpoints on the same real states (5 agents averaged). p_active = mean P(ACTIVE) = sampled behaviour;',
       'argmax = share of states where the greedy test picks ACTIVE; max_prob = how sure the policy is (1 = certain);',
       'train = sampled policy during that 50-episode window of training (ACTIVE share, drop %).', '',
       f"{'seed':>6} {'ep':>4} {'p_active':>9} {'argmax':>7} {'max_prob':>9} {'train ACTIVE':>13} {'train drop%':>12}"]
for r in rows:
    txt.append(f"{r['seed']:>6} {r['episode']:>4} {r['p_active']:9.2f} {r['argmax_active']:7.2f} {r['max_prob']:9.2f} "
               f"{r['train_active']:13.2f} {r['train_drop_pct']:12.1f}")
(ROOT / 'analysis' / 'ppo_why.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))


# ---- graph: one panel per seed ----
# Green = P(ACTIVE) (sampled, training-time); black = greedy test picks ACTIVE; grey dashed = policy certainty.
fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
for ax, s in zip(axes, SEEDS):
    rs = [r for r in rows if r['seed'] == s]
    e = [r['episode'] for r in rs]
    ax.plot(e, [r['p_active'] for r in rs], marker='o', ms=4, color='#2ca02c', lw=1.8, label='P(ACTIVE) (sampled)')
    ax.plot(e, [r['argmax_active'] for r in rs], marker='s', ms=4, color='black', lw=1.8, label='Greedy test picks ACTIVE')
    ax.plot(e, [r['max_prob'] for r in rs], ls='--', color='#888888', lw=1.2, label='Certainty (max prob)')
    ax.set_title(f'Seed {s}')
    ax.set_xlabel('Checkpoint (episode)')
    ax.set_ylim(-.03, 1.03)
    ax.grid(alpha=.3)
axes[0].set_ylabel('Share / probability')
axes[-1].legend(fontsize=8, loc='lower right')
fig.suptitle('Federated PPO: sampled policy vs greedy test', fontsize=12)
fig.tight_layout()
(ROOT / 'graphs' / '5-ppo').mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / 'graphs' / '5-ppo' / 'ppo_why.png', dpi=150)
print('written analysis/ppo_why.txt, csv/ppo_why.csv, graphs/5-ppo/ppo_why.png')
