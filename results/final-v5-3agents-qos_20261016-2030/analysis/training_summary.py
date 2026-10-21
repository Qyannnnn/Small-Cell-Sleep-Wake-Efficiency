"""Training summary for final v5: per method, mean over 3 seeds of the first and last 100 training episodes,
plus synthetic/Milan evaluation numbers for the jobs that have finished.
Usage: python3 analysis/training_summary.py   (run from the final-v5 folder; writes analysis/training_summary.txt)"""
import csv, glob, os, statistics as st
from collections import defaultdict

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
METHODS = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']
STEP_S = 0.001
out = []


def say(s=''):
    print(s); out.append(s)


def stats(rows):
    e = sum(float(r['modeled_energy_j']) for r in rows); t = sum(float(r['steps']) for r in rows) * STEP_S
    dl = sum(float(r['delivered_packets']) for r in rows); dr = sum(float(r['dropped_packets']) for r in rows)
    act = sum(float(r['action_active']) for r in rows); n = sum(float(r['steps']) for r in rows)
    return dict(power=e / t, drop=100 * dr / max(1, dl + dr), active=100 * act / n,
                reward=st.mean(float(r['mean_reward']) for r in rows))


def window(rows, lo, hi):
    return [r for r in rows if lo <= int(r['episode']) < hi]


say('TRAINING (CP2 load U(0.3, 2.0), 600 episodes x 128 steps, 7 SBS agents); mean over seeds 13/10013/20013')
say(f'{"method":15s} {"window":>10s} {"reward":>7s} {"power W":>8s} {"drop %":>7s} {"ACTIVE %":>9s}')
for m in METHODS:
    for lo, hi in [(0, 100), (500, 600)]:
        per_seed = [stats(window(list(csv.DictReader(open(f))), lo, hi))
                    for f in sorted(glob.glob(f'training/{m}-seed*/episodes.csv'))]
        avg = {k: st.mean(s[k] for s in per_seed) for k in per_seed[0]}
        say(f'{m:15s} {f"ep {lo}-{hi - 1}":>10s} {avg["reward"]:7.3f} {avg["power"]:8.2f} {avg["drop"]:7.2f} {avg["active"]:9.1f}')
    say()
say('Note: training reward uses each method\'s own w_L (DDQN 6, PPO 3, Q 3), so compare rewards within a method only.')

say()
say('EVALUATION so far (greedy, seed 90000 / Milan seed 95000); SBS power W / drop % / ACTIVE %, mean over finished seeds')
evals = defaultdict(list)
for d in sorted(glob.glob('evaluation/*')):
    if not os.path.isdir(d) or not os.path.exists(f'{d}/summary.json'):
        continue
    name = os.path.basename(d)
    method, scen = name.rsplit('-l', 1) if '-lmilan' not in name else name.split('-lmilan')
    scen = scen if '-lmilan' not in name else 'milan' + scen
    method = method.rsplit('-seed', 1)[0]
    evals[(method, scen)].append(stats(list(csv.DictReader(open(f'{d}/episodes.csv')))))
scens = ['0.1', '0.3', '0.5', '1', '1.5', '2', 'milan-2013-11-06', 'milan-2013-11-10']
say(f'{"method":15s} ' + ' '.join(f'{s.replace("milan-2013-", "M"):>17s}' for s in scens))
for m in ['always-active'] + METHODS:
    cells = []
    for s in scens:
        v = evals.get((m, s))
        cells.append(f'{st.mean(x["power"] for x in v):5.2f}/{st.mean(x["drop"] for x in v):5.1f}/{st.mean(x["active"] for x in v):3.0f}'
                     f'{"" if m == "always-active" else f"({len(v)})"}' if v else '-')
    say(f'{m:15s} ' + ' '.join(f'{c:>17s}' for c in cells))
say('(n) = seeds finished. M11-06 = Wed 6 Nov 2013 (weekday), M11-10 = Sun 10 Nov 2013.')
open('analysis/training_summary.txt', 'w').write('\n'.join(out) + '\n')
