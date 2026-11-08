"""v19 PPO, second check: what does the TESTED PPO model do in a sleeping cell whose queue is filling up?

Uses each PPO model's own load-1.0 test run (evaluation/fed-ppo-seed<s>-l1/transitions.jsonl, the chosen checkpoint).
State inputs (CP2): 0 traffic, 1 buffer, 2 SINR, 3-6 mode one-hot (ACTIVE, SM1, SM2, SM3), 7 dwell, 8 transition, 9 MBS free.
For states where the cell is ASLEEP (mode not ACTIVE), ACTIVE is allowed and the buffer is filling (> 0.2):
  p_wake  = mean probability of ACTIVE  -> the sampled (training-time) policy wakes up within about 1/p_wake steps
  greedy  = share of those states where argmax = ACTIVE -> the greedy test wakes up
Writes analysis/ppo_why_asleep.txt.  Usage: python3 analysis/ppo_why_asleep.py  (from the run folder)"""
import importlib.util, json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('rl_agents', ROOT.parent.parent / 'rl-agents.py')
rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rl)
SEEDS = ['13', '10013', '20013', '30013', '40013']


# ---- the tested model of one seed on its own asleep-with-backlog states ----
def check(seed):
    run = ROOT / 'evaluation' / f'fed-ppo-seed{seed}-l1'
    nets = {}
    for i in range(5):
        net = rl.ActorCritic()
        net.load_state_dict(torch.load(ROOT / 'selected' / f'fed-ppo-seed{seed}' / f'agent-{i}.pt', map_location='cpu', weights_only=False)['online'])
        nets[i] = net
    p_wake, greedy, n_asleep, n_all = [], [], 0, 0
    with open(run / 'transitions.jsonl') as f:
        for line in f:
            t = json.loads(line)
            n_all += 1
            s, m = t['state'], t['mask']
            if s[3] < .5:
                n_asleep += 1
            if s[3] < .5 and m[0] > .5 and s[1] > .2:
                with torch.no_grad():
                    dist, _ = nets[t['agent']](torch.tensor([s], dtype=torch.float32), torch.tensor([m]) > .5)
                p = dist.probs[0]
                p_wake.append(float(p[0]))
                greedy.append(int(p.argmax()) == 0)
    return n_all, n_asleep, len(p_wake), np.mean(p_wake) if p_wake else np.nan, np.mean(greedy) if greedy else np.nan, \
        np.percentile(p_wake, [10, 50, 90]) if p_wake else [np.nan] * 3


lines = ['Tested PPO models (chosen checkpoints), own load-1.0 test run. Asleep + ACTIVE allowed + buffer > 0.2:',
         f"{'seed':>6} {'asleep share':>13} {'states':>7} {'mean P(wake)':>13} {'greedy wakes':>13}   P(wake) p10 / p50 / p90"]
for s in SEEDS:
    n_all, n_asleep, n, pw, g, q = check(s)
    lines.append(f'{s:>6} {n_asleep / n_all:13.2f} {n:7d} {pw:13.2f} {g:13.2f}   {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}')
(ROOT / 'analysis' / 'ppo_why_asleep.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
