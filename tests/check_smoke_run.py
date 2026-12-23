"""Check that run_experiment.py trains with exactly the settings of the final runs.

Compares the config.json of every training run of a smoke run (run_experiment.py --smoke) with the stored config of
the final run (final-results/configs/). Only the values that a smoke run changes on purpose may differ: episodes,
seed, output folder, the number of learning-rate decay updates (it follows the number of episodes) and the torch
version. PPO must be tested with sampled actions.
Usage: PYTHONPATH=. .venv/bin/python tests/check_smoke_run.py results/smoke
"""
import json
import sys
from pathlib import Path

SMOKE = Path(sys.argv[1])
FINAL = Path(__file__).resolve().parents[1] / 'final-results' / 'configs'
ALLOWED = {'episodes', 'seed', 'output', 'anneal_updates', 'torch_version'}


def flat(d, prefix=''):
    """{'a.b': value} for every leaf of a nested dict."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


ok = True
for method in ('fed-ddqn', 'ind-ddqn', 'fed-ppo', 'fed-qlearning'):
    new = flat(json.loads((SMOKE / 'training' / f'{method}-seed13' / 'config.json').read_text()))
    old = flat(json.loads((FINAL / f'{method}-seed13.json').read_text()))
    diff = sorted(k for k in set(new) | set(old) if new.get(k) != old.get(k) and k.split('.')[-1] not in ALLOWED)
    print(f'{method:14s}', 'same settings as the final run' if not diff else f'DIFFERENT: {diff}')
    ok &= not diff

ppo = json.loads((SMOKE / 'tests' / 'fed-ppo-seed13' / 'config.json').read_text())
print('PPO test with sampled actions:', ppo['sample_actions'])
ok &= ppo['sample_actions'] is True
print('check_smoke_run', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
