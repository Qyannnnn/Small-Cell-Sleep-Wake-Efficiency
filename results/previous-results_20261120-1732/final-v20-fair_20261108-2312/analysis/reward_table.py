#!/usr/bin/env python3
"""v20 reward per agent in one table: training -> validation -> every test.

No new simulation: reads the saved v20 files.
  training   : csv/training_episode_metrics.csv (reward_logged; Always ACTIVE = training replay on the same loads)
  validation : graphs/6-validation/validation_summary.csv (reward of the chosen copy, seed 90000)
  tests      : test-seeds-v20*/summary.txt (150 seeds) and csv/reward_terms_by_seed.csv (Milan week)
All values = reward per SBS per step, mean over the 5 training seeds.
Usage : .venv/bin/python results/final-v20-fair_20261108-2312/analysis/reward_table.py
Output: analysis/reward_table.txt, csv/reward_table.csv
"""
import csv
import re
import statistics as st
from pathlib import Path


# ---- 1. Where the data is ----
# PPO trains once (always sampled while training), so both PPO rows share the same training reward.
FINAL = Path(__file__).resolve().parents[1]
R = FINAL.parent
AGENTS = ['fed-ddqn', 'fed-ppo-sampled', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']
LABEL = {'fed-ddqn': 'Fed DDQN', 'fed-ppo-sampled': 'Fed PPO (sampled)', 'fed-ppo': 'Fed PPO (greedy)',
         'fed-qlearning': 'Fed Q-learning', 'ind-ddqn': 'Ind DDQN', 'always-active': 'Always ACTIVE'}
TRAIN_NAME = {'fed-ppo-sampled': 'fed-ppo'}
VAL_NAME = {'fed-ddqn': 'Federated DDQN', 'fed-ppo-sampled': 'Federated PPO (sampled)',
            'fed-ppo': 'Federated PPO (greedy)', 'fed-qlearning': 'Federated Q-learning', 'ind-ddqn': 'Independent DDQN'}
TESTS = {'Random': 'test-seeds-v20_20261108-2312', 'Load 0.3': 'test-seeds-v20-load0.3_20261108-2312',
         'Load 0.5': 'test-seeds-v20-load0.5_20261108-2312', 'Load 1.0': 'test-seeds-v20-load1.0_20261108-2312'}


# ---- 2. Training reward ----
# Mean over seeds of each seed's mean reward in an episode window: start (ep 0-99) and end (ep 500-599).
def train_reward(rows, agent, lo, hi):
    name = TRAIN_NAME.get(agent, agent)
    seeds = sorted({r['seed'] for r in rows if r['method'] == name})
    per = [st.mean(float(r['reward_logged']) for r in rows
                   if r['method'] == name and r['seed'] == s and lo <= int(r['episode']) <= hi) for s in seeds]
    return st.mean(per)


train = list(csv.DictReader(open(FINAL / 'csv' / 'training_episode_metrics.csv')))


# ---- 3. Validation and test reward ----
# Validation = mean of the 5 chosen copies (Always ACTIVE has no checkpoint choice).
# Tests: the "reward x.xxx" field of each summary line; Milan: mean over seeds of the 7-day mean.
val = list(csv.DictReader(open(FINAL / 'graphs' / '6-validation' / 'validation_summary.csv')))
LINE = re.compile(r'^(\S+)\s+saving.*?reward ([\d.]+)')


def test_reward(folder):
    out = {}
    for line in (R / folder / 'summary.txt').read_text().splitlines():
        m = LINE.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


tests = {t: test_reward(f) for t, f in TESTS.items()}
terms = [r for r in csv.DictReader(open(FINAL / 'csv' / 'reward_terms_by_seed.csv')) if r['test'] == 'milan']


def milan_reward(agent):
    rs = [r for r in terms if r['method'] == agent]
    seeds = sorted({r['seed'] for r in rs})
    return st.mean(st.mean(float(r['reward']) for r in rs if r['seed'] == s) for s in seeds)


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
txt = ['v20 reward per SBS per step, mean of 5 training seeds (weights E 1, R 2, L 3, D 2, C 0.2).',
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
