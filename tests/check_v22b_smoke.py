"""Check that the v22b smoke run used the intended design: training loads 0.3-2.0, no QoS penalty, federated / independent
as named, v21 grid settings with the learning-rate decay, PPO tested with sampled actions.
Usage: python3 tests/check_v22b_smoke.py results/final-v22b-smoke_<ts>"""
import json
import sys
from pathlib import Path

F = Path(sys.argv[1])
for m in ('fed-ddqn', 'ind-ddqn', 'fed-ppo', 'ind-ppo', 'fed-qlearning'):
    c = json.loads((F / 'training' / f'{m}-seed13' / 'config.json').read_text())
    t, a = c['train'], c['agent_config']
    print(f"{m:14s} load {t['load_low']}-{t['load_high']} federated {t['federated']} eps {t['epsilon_horizon']} "
          f"qos {c['network']['qos_penalty']} lr {a['learning_rate']} decay {a['lr_final_fraction']} "
          f"over {a['anneal_updates']} updates")
for m in ('fed-ppo', 'fed-ddqn'):
    c = json.loads((F / 'tests' / 'load0.5' / f'{m}-seed13' / 'config.json').read_text())
    print(f'test {m}: sample_actions {c["sample_actions"]}')
