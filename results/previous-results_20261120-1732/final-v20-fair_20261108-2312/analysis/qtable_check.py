"""Look inside the tested v20 Q-tables (copy of the v19 check) (selected/fed-qlearning-*/agent-0.pt; FedAvg makes all 5 agents equal):
which actions were tried, and whether ACTIVE wins only because sleep was never tried (zero start) or also when it was.
Run from the fyp-gym-bridge folder: .venv/bin/python results/final-v20-fair_20261108-2312/analysis/qtable_check.py"""
import glob, importlib.util, sys
import numpy as np, torch
spec = importlib.util.spec_from_file_location('rl_agents', 'rl-agents.py'); rl = importlib.util.module_from_spec(spec); spec.loader.exec_module(rl)
SIZES = rl._SIZES
NAMES = ['ACTIVE', 'SM1', 'SM2', 'SM3']
for d in sorted(glob.glob('results/final-v20-fair_20261108-2312/selected/fed-qlearning-seed*')):
    f = sorted(glob.glob(d + '/agent-0*.pt'))[0]
    sd = torch.load(f, map_location='cpu', weights_only=False)['online']
    q, n = sd['q'].numpy(), sd['visits'].numpy()
    # rows where the SBS is ACTIVE and not in transition (all four actions can be chosen there)
    idx = np.array(np.unravel_index(np.arange(rl.NUM_STATES), SIZES)).T
    choose = (idx[:, 3] == 0) & (idx[:, 5] == 0)
    seen = choose & (n.sum(1) > 0)
    rows = np.flatnonzero(seen)
    best = q[rows].argmax(1)
    tried_all = (n[rows] > 0).all(1)
    sleep_n = n[rows, 1:].sum(1); act_n = n[rows, 0]
    print(f'\n{d.split("/")[-1]}  ({f.split("/")[-1]})')
    print(f'  rows visited: {int((n.sum(1) > 0).sum())} of {rl.NUM_STATES}; decision rows (ACTIVE, no transition) visited: {len(rows)}')
    print(f'  visits per action overall: ' + ', '.join(f'{NAMES[a]} {n[:, a].sum() / n.sum():.0%}' for a in range(4)))
    print(f'  decision rows where greedy picks: ' + ', '.join(f'{NAMES[a]} {int((best == a).sum())}' for a in range(4)))
    print(f'  decision rows where every action was tried at least once: {int(tried_all.sum())} of {len(rows)}')
    print(f'  in decision rows, ACTIVE tried {act_n.sum():.0f} times vs all sleep actions {sleep_n.sum():.0f}')
    w = rows[tried_all & (best == 0)]
    if len(w):
        gap = q[w, 0] - q[w, 1:].max(1)
        print(f'  rows where ACTIVE wins although sleep was tried: {len(w)}; Q(ACTIVE) - best sleep Q: median {np.median(gap):.2f}')
    print(f'  mean Q: ' + ', '.join(f'{NAMES[a]} {q[rows, a][n[rows, a] > 0].mean():.2f}' if (n[rows, a] > 0).any() else f'{NAMES[a]} -' for a in range(4)))
