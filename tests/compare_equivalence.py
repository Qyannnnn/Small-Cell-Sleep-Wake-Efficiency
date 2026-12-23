"""Compare the old and new runs of check_equivalence.sh value by value.
steps.csv: every column of every row; episodes.csv: every column both files have; fedavg.jsonl: every round.
Usage: python tests/compare_equivalence.py <output folder>   (writes equivalence.txt there)"""
import csv
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
PAIRS = [('ddqn', 'old-ddqn', 'new-ddqn'), ('ppo', 'old-ppo', 'new-ppo'), ('qlearning', 'old-qlearning', 'new-qlearning'),
         ('test ddqn', 'old-test-ddqn', 'new-test-ddqn'), ('test ppo', 'old-test-ppo', 'new-test-ppo'),
         ('test qlearning', 'old-test-qlearning', 'new-test-qlearning'), ('test always ACTIVE', 'old-test-aa', 'new-test-aa')]


def rows(path):
    return list(csv.DictReader(open(path))) if path.exists() else None


def compare_csv(old, new, skip=()):
    a, b = rows(old), rows(new)
    if a is None or b is None:
        return 'MISSING'
    if len(a) != len(b):
        return f'DIFFERENT row count {len(a)} vs {len(b)}'
    cols = [c for c in a[0] if c in b[0] and c not in skip]
    for k, (x, y) in enumerate(zip(a, b)):
        for c in cols:
            if x[c] != y[c]:
                return f'DIFFERENT at row {k + 1}, column {c}: {x[c]} vs {y[c]}'
    return f'identical ({len(a)} rows, {len(cols)} columns)'


lines, ok = [], True
for label, old, new in PAIRS:
    o, n = OUT / old, OUT / new
    # The old Always ACTIVE script logged epsilon = 1.0 although a fixed policy never explores; the new one logs 0.
    # That column is only a label, so it is left out for the baseline (every other column must match).
    skip = ('epsilon', 'epsilon_start', 'epsilon_end') if new == 'new-test-aa' else ()
    res = [f'steps.csv {compare_csv(o / "steps.csv", n / "steps.csv", skip)}',
           f'episodes.csv {compare_csv(o / "episodes.csv", n / "episodes.csv", skip)}']
    if not label.startswith('test'):
        fa = [json.loads(l) for l in open(o / 'fedavg.jsonl')] if (o / 'fedavg.jsonl').exists() else None
        fb = [json.loads(l) for l in open(n / 'fedavg.jsonl')] if (n / 'fedavg.jsonl').exists() else None
        res.append(f'fedavg.jsonl {"identical (%d rounds)" % len(fa) if fa == fb and fa is not None else "DIFFERENT"}')
    ok &= all('identical' in r for r in res)
    lines.append(f'{label:20s} ' + ' | '.join(res))
lines.append('ALL IDENTICAL' if ok else 'NOT IDENTICAL')
(OUT / 'equivalence.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
