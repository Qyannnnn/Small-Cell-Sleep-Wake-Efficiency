"""Hard-link finished final-run trainings/evaluations whose trainer arguments equal the new grid choice.
Usage: link_finals.py <new final folder> <grid folder with best.json> <earlier final folders...>
A method is reused only if the earlier run's experiment.json gives exactly the same trainer arguments (compared as
flag -> values, order ignored), the same episodes/FedAvg settings and the same Milan trace, and every seed is finished."""
import json, os, shutil, sys
from pathlib import Path

METHODS = {'fed-ddqn': 'ddqn', 'fed-ppo': 'ppo', 'fed-qlearning': 'qlearning', 'ind-ddqn': 'ddqn'}
SEEDS = ['13', '10013', '20013', '30013', '40013']
new, grid, earlier = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
best = json.loads((grid / 'best.json').read_text())['best']


def as_dict(args):
    out, key = {}, None
    for t in args:
        if t.startswith('--'):
            key = t; out[key] = []
        else:
            out[key].append(t)
    return {k: [float(x) if x.replace('.', '', 1).isdigit() else x for x in v] for k, v in out.items()}


(new / 'training').mkdir(parents=True, exist_ok=True); (new / 'evaluation').mkdir(parents=True, exist_ok=True)
log = []
for m, algo in METHODS.items():
    want = as_dict(best[algo]['args'])
    for old in earlier:
        ej = old / 'experiment.json'
        if not ej.exists():
            continue
        e = json.loads(ej.read_text())
        if m not in e.get('hyper', {}) or as_dict(e['hyper'][m]) != want:
            continue
        if (e.get('episodes'), str(e.get('fedavg_interval')), e.get('fedavg_scope')) != (600, '1000', 'all') or 'milan-week' not in str(e.get('trace')):
            continue
        runs = [old / 'training' / f'{m}-seed{s}' for s in SEEDS]
        if not all((r / 'summary.json').exists() for r in runs):
            continue
        for r in runs:
            dst = new / 'training' / r.name
            if not dst.exists():
                shutil.copytree(r, dst, copy_function=os.link)
        for d in old.glob(f'evaluation/{m}-seed*'):
            dst = new / 'evaluation' / d.name
            if d.is_dir() and not dst.exists():
                shutil.copytree(d, dst, copy_function=os.link)
        log.append(f'{m}: reused {old.name} (same arguments: {best[algo]["name"]})')
        break
    else:
        log.append(f'{m}: train new ({best[algo]["name"]})')
src = next((o for o in earlier if (o / 'evaluation').exists() and any(o.glob('evaluation/always-active-lmilan-2013-11-04'))), None)
if src:
    for d in src.glob('evaluation/always-active-*'):
        dst = new / 'evaluation' / d.name
        if d.is_dir() and not dst.exists():
            shutil.copytree(d, dst, copy_function=os.link)
(new / 'REUSED.txt').write_text('\n'.join(log) + '\n')
print('\n'.join(log))
