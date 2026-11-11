#!/usr/bin/env python3
"""v19 reward per agent in one table: training -> validation -> every test (same layout as the v20 reward_table.py).

No new simulation: reads the saved v19 files.
  training   : csv/training_episode_metrics.csv (reward_logged; Always ACTIVE = training replay on the same loads)
  validation : graphs/6-validation/validation_summary.csv (reward of the chosen copy, seed 90000)
  tests      : test-seeds-v19*/summary.txt (150 seeds); PPO sampled from ppo-sampled-v19_20261108-1307/test-seeds-*
  Milan      : ppo-sampled-v19_20261108-1307/combined-view/csv/milan_summary.csv (all agents incl. PPO sampled;
               mean of the 7 day means)
All values = reward per SBS per step, mean over the 5 training seeds.
Usage : .venv/bin/python results/final-v19-fixed42_20261104-1215/analysis/reward_table.py
Output: analysis/reward_table.txt, csv/reward_table.csv
"""
import csv
import re
import statistics as st
from pathlib import Path


# ---- 1. Where the data is ----
# PPO trains once (always sampled while training), so both PPO rows share the same training reward.
# The v19 PPO sampled tests live in their own re-selection folder.
FINAL = Path(__file__).resolve().parents[1]
R = FINAL.parent
SAMPLED = R / 'ppo-sampled-v19_20261108-1307'
AGENTS = ['fed-ddqn', 'fed-ppo-sampled', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']
LABEL = {'fed-ddqn': 'Fed DDQN', 'fed-ppo-sampled': 'Fed PPO (sampled)', 'fed-ppo': 'Fed PPO (greedy)',
         'fed-qlearning': 'Fed Q-learning', 'ind-ddqn': 'Ind DDQN', 'always-active': 'Always ACTIVE'}
TRAIN_NAME = {'fed-ppo-sampled': 'fed-ppo'}
VAL_NAME = {'fed-ddqn': 'Federated DDQN', 'fed-ppo-sampled': 'Federated PPO (sampled)',
            'fed-ppo': 'Federated PPO (greedy)', 'fed-qlearning': 'Federated Q-learning', 'ind-ddqn': 'Independent DDQN'}
TESTS = {  # test -> (v19 folder, PPO sampled folder)
    'Random': ('test-seeds-v19_20261104-1215', 'test-seeds-random'),
    'Load 0.3': ('test-seeds-v19-load0.3_20261104-1215', 'test-seeds-load0.3'),
    'Load 0.5': ('test-seeds-v19-load0.5_20261104-1215', 'test-seeds-load0.5'),
    'Load 1.0': ('test-seeds-v19-load1.0_20261104-1215', 'test-seeds-load1.0'),
}


# ---- 2. Training reward ----
# Mean over seeds of each seed's mean reward in an episode window: start (ep 0-99) and end (ep 500-599).
def train_reward(rows, agent, lo, hi):
    name = TRAIN_NAME.get(agent, agent)
    seeds = sorted({r['seed'] for r in rows if r['method'] == name})
    per = [st.mean(float(r['reward_logged']) for r in rows
                   if r['method'] == name and r['seed'] == s and lo <= int(r['episode']) <= hi) for s in seeds]
    return st.mean(per)


train = list(csv.DictReader(open(FINAL / 'csv' / 'training_episode_metrics.csv')))


# ---- 3. Validation, test and Milan reward ----
# Tests: the "reward x.xxx" field of each summary line; the fed-ppo line of the sampled folder = PPO sampled.
val = list(csv.DictReader(open(FINAL / 'graphs' / '6-validation' / 'validation_summary.csv')))
LINE = re.compile(r'^(\S+)\s+saving.*?reward ([\d.]+)')


def read_rewards(path):
    out = {}
    for line in path.read_text().splitlines():
        m = LINE.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


tests = {}
for t, (main, samp) in TESTS.items():
    tests[t] = read_rewards(R / main / 'summary.txt')
    tests[t]['fed-ppo-sampled'] = read_rewards(SAMPLED / samp / 'summary.txt')['fed-ppo']

milan_rows = list(csv.DictReader(open(SAMPLED / 'combined-view' / 'csv' / 'milan_summary.csv')))


def milan_reward(agent):
    return st.mean(float(r['reward_per_step_mean']) for r in milan_rows if r['method'] == agent)


# ---- 4. Build the table, write txt + csv ----
# '-' = not applicable (Always ACTIVE has no validation choice).
cols = ['Train ep 0-99', 'Train ep 500-599', 'Validation', 'Test random', 'Test load 0.3', 'Test load 0.5',
        'Test load 1.0', 'Milan week']
rows = []
for a in AGENTS:
    v = [float(r['reward']) for r in val if r['agent'] == VAL_NAME.get(a)]
    rows.append({'Agent': LABEL[a],
                 'Train ep 0-99': train_reward(train, a, 0, 99),
                 'Train ep 500-599': train_reward(train, a, 500, 599),
                 'Validation': st.mean(v) if v else None,
                 'Test random': tests['Random'].get(a), 'Test load 0.3': tests['Load 0.3'].get(a),
                 'Test load 0.5': tests['Load 0.5'].get(a), 'Test load 1.0': tests['Load 1.0'].get(a),
                 'Milan week': milan_reward(a)})

fmt = lambda x: '-' if x is None else f'{x:.3f}'
head = f"{'Agent':20s}" + ''.join(f'{c:>18s}' for c in cols)
txt = ['v19 reward per SBS per step, mean of 5 training seeds (weights E 1, R 2, L 3, D 2, C 0.2).',
       'Training: PPO always samples while training, so both PPO rows share one training run. Training loads go up to',
       '2.0 and include exploration, so training reward is not directly comparable with test reward.', '',
       head, '-' * len(head)]
txt += [f"{r['Agent']:20s}" + ''.join(f'{fmt(r[c]):>18s}' for c in cols) for r in rows]
(FINAL / 'analysis' / 'reward_table.txt').write_text('\n'.join(txt) + '\n')
with open(FINAL / 'csv' / 'reward_table.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['Agent'] + cols)
    w.writeheader()
    w.writerows({k: (fmt(v) if k != 'Agent' else v) for k, v in r.items()} for r in rows)
print('\n'.join(txt))
