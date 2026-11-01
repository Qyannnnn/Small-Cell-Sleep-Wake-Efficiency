"""Pick one shared drop weight w_L from a w_L sweep (grid-search.py preset v10wl) and write a grid folder whose best.json
gives every agent its earlier grid settings with that w_L (input of run-final-experiment.py --grid-dir).

Rule (fixed before the sweep was run): the smallest w_L at which the proposed agent (DDQN) is feasible under the grid
rule (drop <= 2% at every validation load in every seed, or from v13 at most 2 points above always ACTIVE; load 1.5
within 2 points of always ACTIVE); if no w_L is
feasible, the w_L with the smallest worst-case violation (ties: the smaller w_L).

Usage: python3 pick-wl.py --sweep results/grid-v10wl-..._<t> --settings results/grid-v9-wl3_<t>/best.json --output results/grid-v10-wl_<t>
Writes <output>/best.json (w_L in its folder name is added by the caller), <output>/pick.txt"""
import argparse, csv, json, shutil
from pathlib import Path

import code_version

ap = argparse.ArgumentParser()
ap.add_argument('--sweep', type=Path, required=True)
ap.add_argument('--settings', type=Path, required=True)
ap.add_argument('--agent', default='ddqn')
ap.add_argument('--output', type=Path, required=True)
args = ap.parse_args()
rows = [r for r in csv.DictReader(open(args.sweep / 'ranking.csv')) if r['algo'] == args.agent]
for r in rows:
    r['wl'] = float(json.loads(r['params'])['w_loss'])
feasible = sorted((r for r in rows if r['feasible'] == 'True'), key=lambda r: r['wl'])
pick = feasible[0] if feasible else sorted(rows, key=lambda r: (float(r['violation']), r['wl']))[0]
W = pick['wl']
best = json.loads(args.settings.read_text())
for algo, b in best['best'].items():
    a = b['args']; i = a.index('--weights')
    a[i + 3] = f'{W:g}'
    b['name'] = b['name'].rsplit('-wl', 1)[0] + f'-wl{W:g}'
    b['params']['w_loss'] = f'{W:g}'
    b['rule'] = f'settings from {args.settings.parent.name}; shared w_L {W:g} picked by pick-wl.py from {args.sweep.name}'
best['picked_w_loss'] = W
args.output.mkdir(parents=True, exist_ok=True)
code_version.write(args.output)
(args.output / 'best.json').write_text(json.dumps(best, indent=2))
for f in ('ranking.csv', 'ranking.txt', 'grid_search.png'):
    if (args.sweep / f).exists():
        shutil.copy2(args.sweep / f, args.output / f'sweep_{f}')
lines = [f'w_L sweep {args.sweep.name}, agent {args.agent}:']
lines += [f"  w_L {r['wl']:g}: feasible {r['feasible']}, worst-case violation {float(r['violation']):.4f}, power {float(r['power_w']):.2f} W, "
          f"mean drop {100 * float(r['drop']):.2f}%, worst drop {100 * float(r['worst_drop']):.2f}%"
          + (f", worst excess over always ACTIVE {100 * float(r['worst_excess']):.2f} points" if r.get('worst_excess') else '') for r in sorted(rows, key=lambda r: r['wl'])]
lines += [f"picked w_L = {W:g} ({'smallest feasible' if feasible else 'no w_L feasible: smallest worst-case violation'}); every agent keeps "
          f"its settings from {args.settings.parent.name} with this w_L"]
(args.output / 'pick.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
print(f'PICKED {W:g}')
