"""Where do the drops at load 0.1 come from? Uses evaluation transitions (greedy policy)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

F = Path(sys.argv[1])
MODES = ['ACTIVE', 'SM1', 'SM2', 'SM3']
for run in ['fed-ddqn-seed13-l0.5', 'fed-ddqn-seed10013-l0.5', 'ind-ddqn-seed13-l0.5', 'fed-ppo-seed13-l0.5']:
    d = F / 'evaluation' / run
    rows = [json.loads(l) for l in open(d / 'transitions.jsonl')]
    if rows and run == 'fed-ddqn-seed13-l0.5':
        print('metric keys:', sorted(rows[0]['metrics']))
    arr = sum(r['metrics']['arrivals'] for r in rows)
    drops = sum(r['metrics']['drops'] for r in rows)
    mode_at_drop = Counter()
    step_hist = Counter()
    act = Counter(r['action'] for r in rows)
    extra = Counter()
    per_agent = defaultdict(lambda: [0, 0])
    for r in rows:
        m = r['metrics']
        per_agent[r['agent']][0] += m['arrivals']; per_agent[r['agent']][1] += m['drops']
        if m['drops']:
            mode_at_drop[MODES[r['state'][3:7].index(1.0)]] += m['drops']
            step_hist[(r['step'] - 1) // 16 * 16] += m['drops']
            for k in m:
                if any(s in k for s in ('overflow', 'expir', 'mbs')) and isinstance(m[k], (int, float)) and m[k]:
                    extra[k] += m[k]
    print(f"\n{run}: arrivals {arr}, drops {drops} ({100*drops/max(1,arr):.1f}%), actions {dict(sorted(act.items()))}")
    print('  mode when the drop was recorded:', dict(mode_at_drop))
    print('  drops by step-in-episode bucket:', dict(sorted(step_hist.items())))
    print('  per SBS arrivals/drops:', {a: tuple(v) for a, v in sorted(per_agent.items())})
    if extra:
        print('  related counters at drop steps:', dict(extra))
