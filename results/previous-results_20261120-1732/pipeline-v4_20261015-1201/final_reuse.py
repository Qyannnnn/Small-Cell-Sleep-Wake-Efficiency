"""Print --reuse arguments for run-final-experiment.py: finished DDQN runs are reused only when the grid
selected exactly the DDQN hyperparameters they were trained with (v3 / step 1: lr 0.001, gamma 0.99,
epsilon horizon 40000, target sync 500)."""
import json, sys
best = json.loads(open(sys.argv[1]).read())['best'].get('ddqn', {}).get('params', {})
fed_prefix, ind_prefix = sys.argv[2], sys.argv[3]
if best == {'lr': '0.001', 'gamma': '0.99', 'epsilon_horizon': '40000', 'target_sync': '500'}:
    print(f'fed-ddqn={fed_prefix} ind-ddqn={ind_prefix}')
