#!/usr/bin/env python3
"""One hyperparameter grid search for every agent in the DF-DRL-ASM framework (CP2 Algorithm 3,
extended from DDQN to PPO and Q-learning, plus the CP2 reward-weight search for the drop weight w_L).

All agents share the same framework and the same rules; only the searched values differ:
  - training: federated (FedAvg), load ~ U(0.3, 2.0) per episode, same seeds, same episode budget
  - validation: greedy policy on unseen traffic (seed 1000) at the preset's validation loads
  - selection (preset rules): a combination is feasible only if EVERY training seed meets the drop
    limit at EVERY selection load, and at the robustness load drops at most `robust_margin` above
    always ACTIVE; best = lowest mean SBS power among feasible combinations. If none is feasible, the
    combination with the smallest worst-case violation is taken and this is recorded.

Presets (the searched values and rules of each grid, kept so every grid stays reproducible):
  v4  44 combinations, 1 seed, gamma searched, mean drop <= 5% at 0.3/0.7/1.0, load 1.5 within +5 points
  v5  24 combinations x 2 seeds, gamma fixed 0.99, w_L in {3, 6, 10}, drop <= 2% at 0.1/0.3/0.7/1.0 in
      every seed, load 1.5 within +2 points of always ACTIVE
  v6ppo  PPO only, w_L in {1, 2} (below the CP2 default 3), otherwise as v5 (run with --algos ppo)
  v9  8 settings per agent x w_L {3, 6} x 3 seeds, v5 rules; rank each w_L with --only w_loss=<W> (shared reward)
  v21 8 settings per agent x 3 seeds (equal tuning budget, supervisor 10 Nov), real-unit reward, v19 rules

Outputs (OUT): <algo>/<combo>/seed<s>/ runs, ranking.json, ranking.csv, ranking.txt, best.json, grid_search.png.
best.json is read by run-final-experiment.py --grid-dir.

Examples:
  python3 grid-search.py --preset v5 --fedavg-interval 1000
  python3 grid-search.py --preset v5 --rank-only --output results/grid-v5-qos_20261016-1200
"""
import argparse, csv, itertools, json, os, shutil, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import code_version
import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable
CP2_WEIGHTS = ['1', '1', '3', '1', '0.2']  # w_E, w_R, w_L, w_D, w_C

PRESETS = {
    'v4': dict(
        grids={'ddqn': {'lr': ['0.001', '0.0005'], 'gamma': ['0.95', '0.99'], 'epsilon_horizon': ['20000', '40000'], 'target_sync': ['200', '500']},
               'ppo': {'lr': ['0.0003', '0.001'], 'gamma': ['0.95', '0.99'], 'rollout': ['256', '512'], 'entropy': ['0.01', '0.001']},
               'qlearning': {'alpha': ['0.05', '0.1', '0.3'], 'gamma': ['0.95', '0.99'], 'epsilon_horizon': ['20000', '40000']}},
        fixed={'ddqn': {}, 'ppo': {}, 'qlearning': {}},
        seeds=['13'], val_loads=['0.3', '0.7', '1', '1.5'], select=['0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='mean'),
    'v5': dict(
        grids={'ddqn': {'lr': ['0.001', '0.0005'], 'epsilon_horizon': ['20000', '40000'], 'w_loss': ['3', '6', '10']},
               'ppo': {'rollout': ['256', '512'], 'w_loss': ['3', '6', '10']},
               'qlearning': {'alpha': ['0.1', '0.3'], 'w_loss': ['3', '6', '10']}},
        fixed={'ddqn': {'gamma': '0.99', 'target_sync': '500'},
               'ppo': {'lr': '0.001', 'gamma': '0.99', 'entropy': '0.01'},
               'qlearning': {'gamma': '0.99', 'epsilon_horizon': '40000'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='every-seed-every-load'),
    # v6ppo: v5 PPO kept every drop <= 1%, so it may be too cautious; same rules, lower drop weights.
    'v6ppo': dict(
        grids={'ppo': {'rollout': ['256', '512'], 'w_loss': ['1', '2']}},
        fixed={'ppo': {'lr': '0.001', 'gamma': '0.99', 'entropy': '0.01'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='every-seed-every-load'),
    # v9: equal tuning effort (8 settings per agent), 3 seeds, w_L 3 and 6; rank each w_L separately with --only w_loss=<W>
    # so every agent shares the same reward. gamma, network size and the ACTIVE warm-up/bias stay shared and fixed.
    'v9': dict(
        grids={'ddqn': {'lr': ['0.001', '0.0005'], 'epsilon_horizon': ['20000', '40000'], 'target_sync': ['200', '500'], 'w_loss': ['3', '6']},
               'ppo': {'lr': ['0.001', '0.0003'], 'rollout': ['256', '512'], 'entropy': ['0.01', '0.001'], 'w_loss': ['3', '6']},
               'qlearning': {'alpha': ['0.05', '0.1', '0.3', '0.5'], 'epsilon_horizon': ['20000', '40000'], 'w_loss': ['3', '6']}},
        fixed={'ddqn': {'gamma': '0.99'}, 'ppo': {'gamma': '0.99'}, 'qlearning': {'gamma': '0.99'}},
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='every-seed-every-load'),
    # v10wl: re-tune only the shared drop weight w_L for the v10 network (run with --env v10). Each agent keeps the
    # settings the v9 grid chose for w_L 3; with w_L 3 the v10 agents fell into the sleep trap (always SM2/SM3).
    'v10wl': dict(
        grids={'ddqn': {'w_loss': ['3', '6', '10', '20']}, 'ppo': {'w_loss': ['3', '6', '10', '20']}},
        fixed={'ddqn': {'gamma': '0.99', 'lr': '0.0005', 'epsilon_horizon': '20000', 'target_sync': '200'},
               'ppo': {'gamma': '0.99', 'lr': '0.001', 'rollout': '512', 'entropy': '0.001'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='every-seed-every-load'),
    # v13wl: the w_L sweep for the v13 network (--env v13: MBS 43 dBm, 23% less traffic per UE than v12). On the validation
    # layout even always ACTIVE loses 5-10% at load 1 (cell-edge UEs at 60-70 m), so an absolute 2% limit cannot be met;
    # feasible = drop at most 2 points above always ACTIVE at every selection load in every seed (loss caused by sleeping).
    'v13wl': dict(
        grids={'ddqn': {'w_loss': ['3', '6', '10', '20']}, 'ppo': {'w_loss': ['3', '6', '10', '20']}},
        fixed={'ddqn': {'gamma': '0.99', 'lr': '0.0005', 'epsilon_horizon': '20000', 'target_sync': '200'},
               'ppo': {'gamma': '0.99', 'lr': '0.001', 'rollout': '512', 'entropy': '0.001'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='excess-every-seed-every-load'),
    # v12wl: the same w_L sweep for the v12 network (run with --env v12: 100 MHz SBS carrier, v9-like traffic per SBS).
    'v12wl': dict(
        grids={'ddqn': {'w_loss': ['3', '6', '10', '20']}, 'ppo': {'w_loss': ['3', '6', '10', '20']}},
        fixed={'ddqn': {'gamma': '0.99', 'lr': '0.0005', 'epsilon_horizon': '20000', 'target_sync': '200'},
               'ppo': {'gamma': '0.99', 'lr': '0.001', 'rollout': '512', 'entropy': '0.001'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='every-seed-every-load'),
    # v16: small fair grid for the v16 network (--env v16, --episodes 400, Wednesday deadline): 2 x 2 settings per agent
    # around the v9 winner (included), CP2 weights fixed (w_L 3), 2 seeds. v15 (v9 settings, 5-10 UEs per SBS) lost 6-12%
    # at loads 0.5-1, so the grid tries longer exploration / slower target sync (DDQN), more entropy / lower lr (PPO), lower
    # alpha / longer exploration (Q). Exploration ends by 40000 steps, inside the 400 x 128 = 51200-step budget.
    # Always ACTIVE itself loses ~2% at load 1 here, so feasible = at most 2 points above always ACTIVE (as v13wl).
    'v16': dict(
        grids={'ddqn': {'epsilon_horizon': ['20000', '40000'], 'target_sync': ['200', '1000']},
               'ppo': {'lr': ['0.001', '0.0003'], 'entropy': ['0.001', '0.01']},
               'qlearning': {'alpha': ['0.3', '0.1'], 'epsilon_horizon': ['20000', '40000']}},
        fixed={'ddqn': {'gamma': '0.99', 'lr': '0.0005', 'w_loss': '3'},
               'ppo': {'gamma': '0.99', 'rollout': '512', 'w_loss': '3'},
               'qlearning': {'gamma': '0.99', 'w_loss': '3'}},
        seeds=['13', '10013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.02, robust_margin=0.02, rule='excess-every-seed-every-load'),

    # v19 (run with --env v19): full re-tune on the fixed 42-UE layout. 8 settings per agent (the v9 grid without w_L),
    # 3 seeds, DDQN with n-step 16 returns, reward weights E 1, R 2, L 3, D 2, C 0.2 for every agent.
    # Rule = the v19 model-selection rule: feasible = drop <= 5% at every selection load in every seed (and load 1.5 at
    # most 5 points above always ACTIVE); best = highest validation reward among feasible combinations.
    'v19': dict(
        grids={'ddqn': {'lr': ['0.001', '0.0005'], 'epsilon_horizon': ['20000', '40000'], 'target_sync': ['200', '500']},
               'ppo': {'lr': ['0.001', '0.0003'], 'rollout': ['256', '512'], 'entropy': ['0.01', '0.001']},
               'qlearning': {'alpha': ['0.05', '0.1', '0.3', '0.5'], 'epsilon_horizon': ['20000', '40000']}},
        fixed={'ddqn': {'gamma': '0.99', 'n_step': '16'}, 'ppo': {'gamma': '0.99'}, 'qlearning': {'gamma': '0.99'}},
        weights=['1', '2', '3', '2', '0.2'],
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='reward-every-seed-every-load'),

    # v19ppo (run with --env v19 --algos ppo): PPO check after the v19 grid, where every PPO setting over-slept
    # (one seed in three dropped ~42% at load 0.7). The slower learning rate 0.0003 over-slept less than 0.001,
    # so this tries 0.0001 with the best rollout/entropy. Everything else = preset v19.
    'v19ppo': dict(
        grids={'ppo': {'lr': ['0.0001'], 'rollout': ['512'], 'entropy': ['0.001']}},
        fixed={'ppo': {'gamma': '0.99'}},
        weights=['1', '2', '3', '2', '0.2'],
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='reward-every-seed-every-load'),

    # v21 (run with --env v21 --fedavg-interval 2000, user OK 12 Nov): the same tuning budget for every agent, 8 settings
    # x 3 seeds x the same episodes. DDQN: lr x exploration length x TD loss (MSE / Huber). PPO: lr x entropy x the v21
    # PPO options off / on (LR anneal to 10%, KL stop 0.02, value normalisation + clipping). PPO lr 0.001 / 0.0003
    # (0.0001 stayed always ACTIVE in grid-v19ppo). Q-learning: alpha x exploration length. Fixed as v20: DDQN and Q
    # n-step 16, DDQN target sync 500 (v19 best), PPO blocks of 500 steps (FedAvg falls at a block end), every
    # federated agent starts from the same model. Rules = v19 (drop <= 5% every seed every load, highest validation reward).
    'v21': dict(
        grids={'ddqn': {'lr': ['0.001', '0.0005'], 'epsilon_horizon': ['20000', '40000'], 'loss': ['mse', 'huber']},
               'ppo': {'lr': ['0.001', '0.0003'], 'entropy': ['0.01', '0.001'], 'ppo_v21': ['off', 'on']},
               'qlearning': {'alpha': ['0.05', '0.1', '0.3', '0.5'], 'epsilon_horizon': ['20000', '40000']}},
        fixed={'ddqn': {'gamma': '0.99', 'n_step': '16', 'target_sync': '500'}, 'ppo': {'gamma': '0.99', 'rollout': '500'},
               'qlearning': {'gamma': '0.99', 'n_step': '16'}},
        extra=['--fed-same-init'],
        weights=['1', '2', '3', '2', '0.2'],
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='reward-every-seed-every-load'),

    # v21q1 (15 Nov 2026): Q-learning redone with ONE-STEP updates. With the 16-step return the table learned the
    # value of the random exploration (results/qfix-v21_20261115-1502: n-step 16 never learns, one-step alpha 0.1
    # reaches fed-DDQN's level). Same budget and rules as v21: alpha x exploration length, 8 settings x 3 seeds.
    'v21q1': dict(
        grids={'qlearning': {'alpha': ['0.05', '0.1', '0.3', '0.5'], 'epsilon_horizon': ['20000', '40000']}},
        fixed={'qlearning': {'gamma': '0.99', 'n_step': '1'}},
        extra=['--fed-same-init'],
        weights=['1', '2', '3', '2', '0.2'],
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='reward-every-seed-every-load'),

    # v21q2 (19 Nov 2026, user chose "fix Q-learning"): in v21q1 the greedy Q policy never slept: the table started at
    # 0, ACTIVE was tried 53.6k times vs 0.8-3.9k per sleep mode and climbed first (diag-v21q1-qtable_20261117-1033).
    # Now every entry starts near the expected return in learning units: Always ACTIVE earns ~0.8 per step x 1/(1-0.99)
    # = ~80; agents ~0.6 -> ~60; searched at 40 and 80. Same budget and rules: 8 settings x 3 seeds, one-step updates.
    'v21q2': dict(
        grids={'qlearning': {'alpha': ['0.05', '0.1'], 'epsilon_horizon': ['20000', '40000'], 'q_init': ['40', '80']}},
        fixed={'qlearning': {'gamma': '0.99', 'n_step': '1'}},
        extra=['--fed-same-init'],
        weights=['1', '2', '3', '2', '0.2'],
        seeds=['13', '10013', '20013'], val_loads=['0.1', '0.3', '0.7', '1', '1.5'], select=['0.1', '0.3', '0.7', '1'], robust='1.5',
        tau=0.05, robust_margin=0.05, rule='reward-every-seed-every-load'),
}
# Grid name -> trainer option ('w_loss' becomes the third reward weight).
FLAG = {'lr': '--lr', 'alpha': '--lr', 'gamma': '--gamma', 'epsilon_horizon': '--epsilon-horizon', 'target_sync': '--target-sync',
        'rollout': '--ppo-rollout', 'entropy': '--ppo-entropy', 'n_step': '--n-step', 'loss': '--ddqn-loss', 'q_init': '--q-init'}
# Switch-type settings: one searched value stands for several trainer flags (v21 PPO options off / on).
EXPAND = {'ppo_v21': {'off': [], 'on': ['--ppo-lr-final', '0.1', '--ppo-target-kl', '0.02', '--ppo-value-norm', '--ppo-value-clip']}}
SHORT = {'lr': 'lr', 'alpha': 'a', 'gamma': 'g', 'epsilon_horizon': 'ke', 'target_sync': 'kt', 'rollout': 'ro', 'entropy': 'ent', 'w_loss': 'wl',
         'n_step': 'n', 'loss': 'loss', 'ppo_v21': 'x', 'q_init': 'qi'}
# Fixed for every agent in every preset.
BASE = {'ddqn': ['--batch-size', '64', '--replay-capacity', '25000', '--hidden', '64', '64', '--warmup-active-episodes', '20',
                 '--explore-active-prob', '0.5'],
        'qlearning': ['--warmup-active-episodes', '20', '--explore-active-prob', '0.5'],
        'ppo': ['--batch-size', '64', '--hidden', '64', '64', '--explore-active-prob', '0.5']}  # PPO: ACTIVE-biased initial policy
VAL_SEED = '1000'

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--preset', choices=list(PRESETS), default='v5')
ap.add_argument('--algos', nargs='+', default=['ddqn', 'ppo', 'qlearning'], choices=['ddqn', 'ppo', 'qlearning'])
ap.add_argument('--episodes', type=int, default=370, help='Same budget for every agent (370 x 128 steps covers the 40000-step epsilon horizon)')
ap.add_argument('--seeds', nargs='+', help='Training seeds per combination (default: the preset\'s)')
ap.add_argument('--fedavg-interval', default='1000'); ap.add_argument('--fedavg-scope', default='all', choices=['all', 'hidden'])
ap.add_argument('--val-episodes', default='2'); ap.add_argument('--parallel', type=int, default=18)
ap.add_argument('--output', type=Path); ap.add_argument('--rank-only', action='store_true')
ap.add_argument('--label', default='qos', help='Short description in the folder name grid-<preset>-<label>_<YYYYMMDD-HHMM>')
ap.add_argument('--only', nargs='*', default=[], metavar='KEY=VALUE',
                help='Keep only combinations with these values, e.g. --only w_loss=3 (same reward weight for every agent)')
ap.add_argument('--reuse-from', nargs='*', type=Path, default=[],
                help='Earlier grid folders: a run whose train/config.json matches a job exactly (same trainer arguments, seed, '
                     'episodes, FedAvg) is hard-linked with its validation results instead of retrained')
ap.add_argument('--env', default='v9', choices=list(envs.ENVS), help='Simulated network set-up (envs.py)')
ap.add_argument('--ppo-sample-actions', action='store_true',
                help='Validate PPO with sampled actions (the policy PPO trains and is tested with); results go to '
                     'eval-sampled-l<load>, so greedy results in eval-l<load> stay untouched')
args = ap.parse_args()
COMMON = envs.ENVS[args.env]['args']
ONLY = dict(s.split('=', 1) for s in args.only)
P = PRESETS[args.preset]
GRIDS, SEEDS = P['grids'], args.seeds or P['seeds']
VAL_LOADS, SELECT, ROBUST, TAU, MARGIN = P['val_loads'], P['select'], P['robust'], P['tau'], P['robust_margin']
OUT = (args.output or HERE / 'results' / f'grid-{args.preset}-{args.label}_{time.strftime("%Y%m%d-%H%M")}').resolve()
OUT.mkdir(parents=True, exist_ok=True)
code_version.write(OUT)  # git commit/tag + uncommitted diff of the code that produced this folder


def combos(algo):
    keys = list(GRIDS[algo])
    for values in itertools.product(*(GRIDS[algo][k] for k in keys)):
        params = dict(zip(keys, values))
        if any(k in params and params[k] != v for k, v in ONLY.items()):
            continue
        yield '-'.join(f'{SHORT[k]}{v}' for k, v in params.items()), params


def cli(algo, params):
    """Trainer arguments for one combination: base + preset fixed values + searched values."""
    allp = {**P['fixed'][algo], **params}
    weights = list(P.get('weights', CP2_WEIGHTS))
    if 'w_loss' in allp:
        weights[2] = allp['w_loss']
    out = ['--algo', algo, *BASE[algo], '--weights', *weights, *P.get('extra', [])]
    for k, v in allp.items():
        if k in EXPAND:
            out += EXPAND[k][v]
        elif k != 'w_loss':
            out += [FLAG[k], v]
    return out


def run(cmd, log):
    with open(log, 'w') as f:
        return subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


def run_dir(algo, name, seed):
    return OUT / algo / name / f'seed{seed}' if len(SEEDS) > 1 else OUT / algo / name


CFG_KEY = {'--algo': 'algo', '--lr': 'lr', '--gamma': 'gamma', '--epsilon-horizon': 'epsilon_horizon', '--target-sync': 'target_sync',
           '--ppo-rollout': 'ppo_rollout', '--ppo-entropy': 'ppo_entropy', '--batch-size': 'batch_size', '--replay-capacity': 'replay_capacity',
           '--warmup-active-episodes': 'warmup_active_episodes', '--explore-active-prob': 'explore_active_prob', '--hidden': 'hidden',
           '--weights': 'weights', '--n-step': 'n_step', '--ddqn-loss': 'ddqn_loss', '--fed-same-init': 'fed_same_init',
           '--ppo-lr-final': 'ppo_lr_final', '--ppo-target-kl': 'ppo_target_kl', '--ppo-value-norm': 'ppo_value_norm',
           '--ppo-value-clip': 'ppo_value_clip', '--q-init': 'q_init'}
_reusable = None


def expected_config(algo, params, seed):
    """The training config.json values a job would produce (only what the job sets explicitly)."""
    exp, key, toks = {}, None, cli(algo, params)
    for t in toks:
        if t.startswith('--'):
            key = CFG_KEY[t]; exp[key] = []
        else:
            exp[key].append(t)
    def value(k, v):
        # flag without a value = switched on; text values (algo, DDQN loss) stay text; numbers become floats
        if not v:
            return 1.0
        if k in ('algo', 'ddqn_loss'):
            return v[0]
        return [float(x) for x in v] if len(v) > 1 else float(v[0])
    exp = {k: value(k, v) for k, v in exp.items()}
    return dict(exp, seed=float(seed), episodes=float(args.episodes), fedavg_interval=float(args.fedavg_interval), fedavg_scope=args.fedavg_scope)


def same(cfg, exp):
    for k, v in exp.items():
        c = cfg.get(k)
        if isinstance(v, str):
            if str(c) != v:
                return False
        elif isinstance(v, list):
            if not isinstance(c, list) or len(c) != len(v) or any(abs(float(a) - b) > 1e-12 for a, b in zip(c, v)):
                return False
        elif c is None or isinstance(c, (list, str)) or abs(float(c) - v) > 1e-12:
            return False
    return True


def find_reusable(algo, params, seed):
    """An earlier grid run with exactly this job's training config (prefer one with every validation load done;
    missing validation loads are evaluated afterwards like any other job)."""
    global _reusable
    if _reusable is None:
        _reusable = [(json.loads(p.read_text()), p.parent.parent) for g in args.reuse_from for p in sorted(g.rglob('train/config.json'))]
    exp = expected_config(algo, params, seed)
    hits = [d for cfg, d in _reusable if same(cfg, exp) and (d / 'train' / 'summary.json').exists()]
    hits.sort(key=lambda d: -sum((d / f'eval-l{l}' / 'summary.json').exists() for l in VAL_LOADS))
    return hits[0] if hits else None


# ---- finished or not ----
# A run counts as done only when its summary.json says PASS. A crashed / killed / timed-out run (no summary,
# or status PARTIAL) is never counted as done: training resumes it, evaluation moves it aside and runs it again.
def finished(d):
    p = d / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def set_aside(d):
    """Move an unfinished evaluation folder to <OUT>/incomplete/ (kept as evidence) so it can be run again."""
    if d.exists():
        dst = OUT / 'incomplete' / f'{d.relative_to(OUT).as_posix().replace("/", "__")}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(d), str(dst))


def train(job):
    algo, name, params, seed = job
    d = run_dir(algo, name, seed)
    if finished(d / 'train'):
        return f'{algo}/{name}/seed{seed} already trained'
    src = find_reusable(algo, params, seed) if args.reuse_from and not d.exists() else None
    if src:
        shutil.copytree(src, d, copy_function=os.link)
        (d / 'REUSED_FROM.txt').write_text(f'{src}\n')
        return f'{algo}/{name}/seed{seed} reused (hard link) from {src}'
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # --resume: continue from train/resume.pt after a crash or restart (starts fresh when there is none).
    rc = run([PY, 'train-ddqn-mbs-experiment.py', *COMMON, *cli(algo, params), '--episodes', str(args.episodes), '--load', '0',
              '--seed', seed, '--fedavg-interval', args.fedavg_interval, '--fedavg-scope', args.fedavg_scope,
              '--max-wall-seconds', '86400', '--resume', '--output', str(d / 'train')], d / 'train.stdout')
    return f'{algo}/{name}/seed{seed} training exit={rc} {int(time.time() - t0)}s'


# ---- validation folder ----
# PPO trains with sampled actions and is tested with them (greedy PPO is a different, untrained policy), so with
# --ppo-sample-actions its validation is sampled too and kept in its own folder next to any greedy one.
def sampled(target):
    return args.ppo_sample_actions and target != 'baseline' and target.relative_to(OUT).parts[0] == 'ppo'


def eval_dir(target, load):
    return (OUT / 'baseline' if target == 'baseline' else target) / (f'eval-sampled-l{load}' if sampled(target) else f'eval-l{load}')


def evaluate(job):
    target, load = job  # target = a run directory (Path) or 'baseline'
    out = eval_dir(target, load)
    if finished(out):
        return None
    set_aside(out)
    if target == 'baseline':
        cmd = [PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0']
    else:
        cmd = [PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', str(target / 'train')]
        cmd += ['--sample-actions'] if sampled(target) else []
    # Validation reward is computed with the CP2 weights for every combination (comparable across w_L).
    rc = run(cmd + ['--episodes', args.val_episodes, '--load', load, '--seed', VAL_SEED, '--output', str(out)], str(out) + '.stdout')
    return f'{out.relative_to(OUT)} exit={rc}' if rc else None


def metrics(d):
    p = d / 'episodes.csv'
    if not p.exists():
        return None
    rs = list(csv.DictReader(p.open()))
    seconds = sum(float(r['steps']) for r in rs) * 1e-3  # SBS-seconds
    deliv = sum(float(r['delivered_packets']) for r in rs)
    drops = sum(float(r['dropped_packets']) for r in rs)
    acts = [sum(float(r[k]) for r in rs) for k in ('action_active', 'action_sm1', 'action_sm2', 'action_sm3')]
    return dict(power=sum(float(r['modeled_energy_j']) for r in rs) / seconds, drop=drops / max(1, drops + deliv),
                reward=st.mean(float(r['mean_reward']) for r in rs), active=acts[0] / max(1, sum(acts)))


def train_tail(d):
    p = d / 'train' / 'episodes.csv'
    rs = list(csv.DictReader(p.open())) if p.exists() else []
    eps = sorted({int(r['episode']) for r in rs})
    tail = [float(r['mean_reward']) for r in rs if eps and int(r['episode']) >= eps[max(0, len(eps) - 50)]]
    return st.mean(tail) if tail else float('nan')


def rank():
    base = {l: metrics(OUT / 'baseline' / f'eval-l{l}') for l in VAL_LOADS}
    if any(v is None for v in base.values()):
        raise SystemExit('baseline evaluation missing')
    rows = []
    for algo in args.algos:
        for name, params in combos(algo):
            per_seed = {s: {l: metrics(eval_dir(run_dir(algo, name, s), l)) for l in VAL_LOADS} for s in SEEDS}
            if any(v is None for ms in per_seed.values() for v in ms.values()):
                continue
            sel_drops = [ms[l]['drop'] for ms in per_seed.values() for l in SELECT]
            sel_excess = [ms[l]['drop'] - base[l]['drop'] for ms in per_seed.values() for l in SELECT]
            robust_excess = max(ms[ROBUST]['drop'] - base[ROBUST]['drop'] for ms in per_seed.values())
            if P['rule'] == 'mean':
                meets = st.mean(sel_drops) <= TAU
            elif P['rule'] == 'excess-every-seed-every-load':
                meets = max(sel_excess) <= TAU
            else:
                meets = max(sel_drops) <= TAU
            robust = robust_excess <= MARGIN
            power = st.mean(ms[l]['power'] for ms in per_seed.values() for l in SELECT)
            row = dict(algo=algo, name=name, params=params, feasible=meets and robust, meets_drop=meets, robust=robust,
                       power_w=power, drop=st.mean(sel_drops), worst_drop=max(sel_drops), worst_excess=max(sel_excess),
                       robust_excess=robust_excess,
                       violation=max(0.0, (max(sel_excess) if P['rule'] == 'excess-every-seed-every-load' else max(sel_drops)) - TAU)
                       + max(0.0, robust_excess - MARGIN),
                       reward=st.mean(ms[l]['reward'] for ms in per_seed.values() for l in SELECT),
                       train_reward_last50=st.mean(train_tail(run_dir(algo, name, s)) for s in SEEDS))
            for l in VAL_LOADS:
                row[f'l{l}_power'] = st.mean(ms[l]['power'] for ms in per_seed.values())
                row[f'l{l}_drop'] = st.mean(ms[l]['drop'] for ms in per_seed.values())
                row[f'l{l}_drop_worst'] = max(ms[l]['drop'] for ms in per_seed.values())
                row[f'l{l}_active'] = st.mean(ms[l]['active'] for ms in per_seed.values())
            rows.append(row)
    # Ranking among feasible combinations: highest validation reward (v19 rule) or lowest SBS power (earlier presets).
    by_reward = P['rule'].startswith('reward')
    best_text = 'highest validation reward among feasible' if by_reward else 'lowest power among feasible'
    rows.sort(key=lambda r: (r['algo'], not r['feasible'],
                             (-r['reward'] if by_reward else r['power_w']) if r['feasible'] else r['violation']))
    best = {}
    for algo in args.algos:
        mine = [r for r in rows if r['algo'] == algo]
        if mine:
            pick = next((r for r in mine if r['feasible']), None)
            rule = best_text
            if pick is None:
                pick = min(mine, key=lambda r: (r['violation'], r['power_w']))
                rule = 'no feasible combination: smallest worst-case violation'
            best[algo] = dict(name=pick['name'], params={**P['fixed'][algo], **pick['params']}, args=cli(algo, pick['params']),
                              feasible=pick['feasible'], power_w=pick['power_w'], drop=pick['drop'], worst_drop=pick['worst_drop'], rule=rule)
    (OUT / 'ranking.json').write_text(json.dumps(rows, indent=2))
    (OUT / 'best.json').write_text(json.dumps(dict(best=best, preset=args.preset, baseline={l: base[l] for l in VAL_LOADS},
                                                   seeds=SEEDS, select_loads=SELECT, robust_load=ROBUST, tau=TAU, robust_margin=MARGIN,
                                                   rule=P['rule'], episodes=args.episodes, fedavg_interval=args.fedavg_interval,
                                                   fedavg_scope=args.fedavg_scope, grids=GRIDS, fixed=P['fixed'], base=BASE,
                                                   weights=P.get('weights', CP2_WEIGHTS)), indent=2))
    flat = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows]
    if flat:
        with open(OUT / 'ranking.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    every = 'every seed and every load' if P['rule'] != 'mean' else 'on average'
    limit = f'drop <= always ACTIVE + {TAU * 100:.0f} points' if P['rule'] == 'excess-every-seed-every-load' else f'drop <= {TAU:.0%}'
    lines = ([f'Restricted to {ONLY} for every agent.'] if ONLY else []) + [f'Preset {args.preset}: seeds {SEEDS}; feasible = {limit} {every} of {SELECT}, and load-{ROBUST} drop',
             f'<= always ACTIVE + {MARGIN * 100:.0f} points in every seed; best = {best_text}.', '',
             f"ALWAYS ACTIVE: power {st.mean(base[l]['power'] for l in SELECT):.2f} W, drop {100 * st.mean(base[l]['drop'] for l in SELECT):.1f}% "
             f"(" + ', '.join(f"{l}: {100 * base[l]['drop']:.1f}%" for l in SELECT) + "), "
             f"load-{ROBUST} drop {100 * base[ROBUST]['drop']:.1f}%"]
    for algo in args.algos:
        mine = [r for r in rows if r['algo'] == algo]
        if not mine:
            continue
        how = ', validated with SAMPLED actions' if algo == 'ppo' and args.ppo_sample_actions else ''
        lines += ['', f'== {algo} ({len(mine)} combinations, fixed {P["fixed"][algo]}{how}) ==',
                  f"{'#':>2s} {'combination':30s} {'ok':>3s} {'power W':>7s} {'drop%':>6s} {'worst%':>7s} "
                  + ' '.join(f'{"d" + l:>6s}' for l in SELECT) + f" {'+@' + ROBUST:>7s} {'val rew':>8s}"]
        for i, r in enumerate(mine, 1):
            lines.append(f"{i:2d} {r['name']:30s} {'yes' if r['feasible'] else 'no':>3s} {r['power_w']:7.2f} {100 * r['drop']:6.1f} "
                         f"{100 * r['worst_drop']:7.1f} " + ' '.join(f"{100 * r[f'l{l}_drop_worst']:6.1f}" for l in SELECT)
                         + f" {100 * r['robust_excess']:+7.1f} {r['reward']:8.3f}")
        lines.append(f"BEST {algo}: {best[algo]['name']} ({best[algo]['rule']})")
    lines.append('\nColumns d<load> = worst seed drop % at that load; +@1.5 = worst seed drop above always ACTIVE at load 1.5 (points).')
    (OUT / 'ranking.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    color = {'ddqn': '#1f77b4', 'ppo': '#2ca02c', 'qlearning': '#9467bd'}
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for algo in args.algos:
        mine = [r for r in rows if r['algo'] == algo]
        if not mine:
            continue
        ax.scatter([100 * r['worst_drop'] for r in mine], [r['power_w'] for r in mine], color=color[algo], alpha=.75, label=algo,
                   marker='o', edgecolors=['black' if r['feasible'] else 'none' for r in mine])
        b = next(r for r in mine if r['name'] == best[algo]['name'])
        ax.scatter(100 * b['worst_drop'], b['power_w'], color=color[algo], marker='*', s=260, edgecolors='black', zorder=3)
        ax.annotate(f"{algo}: {b['name']}", (100 * b['worst_drop'], b['power_w']), fontsize=7, xytext=(6, 4), textcoords='offset points')
    ax.axvline(100 * TAU, ls='--', color='red', lw=1, label=f'drop limit {TAU:.0%}')
    ax.axhline(st.mean(base[l]['power'] for l in SELECT), ls=':', color='#555555', label='always ACTIVE power')
    ax.set_xlabel(f'Worst-seed drop rate over validation loads {"/".join(SELECT)} (%)'); ax.set_ylabel('Mean SBS power (W)')
    ax.set_title(f'Grid search {args.preset}, all agents (star = selected; black edge = feasible)'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'grid_search.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    if not args.rank_only:
        jobs = [(a, n, p, s) for a in args.algos for n, p in combos(a) for s in SEEDS]
        (OUT / 'grid.json').write_text(json.dumps(dict(vars(args), output=str(OUT), seeds=SEEDS, grids={a: GRIDS[a] for a in args.algos},
                                                       fixed=P['fixed'], base=BASE, val_loads=VAL_LOADS, select=SELECT, tau=TAU,
                                                       robust_margin=MARGIN, rule=P['rule'], val_seed=VAL_SEED), indent=2, default=str))
        print(f'grid {args.preset}: {len(jobs)} trainings ({len(jobs) // len(SEEDS)} combinations x {len(SEEDS)} seeds) x {args.episodes} '
              f'episodes, {args.parallel} in parallel -> {OUT}', flush=True)
        with ThreadPoolExecutor(args.parallel) as pool:
            for i, f in enumerate(as_completed([pool.submit(train, j) for j in jobs]), 1):
                print(f'[{i}/{len(jobs)}] {f.result()} {time.strftime("%H:%M")}', flush=True)
        ejobs = [(run_dir(a, n, s), l) for a, n, _, s in jobs for l in VAL_LOADS] + [('baseline', l) for l in VAL_LOADS]
        (OUT / 'baseline').mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.parallel) as pool:
            for f in as_completed([pool.submit(evaluate, j) for j in ejobs]):
                if f.result():
                    print(f.result(), flush=True)
    rank()
    print('GRID DONE', time.strftime('%H:%M:%S'), flush=True)
