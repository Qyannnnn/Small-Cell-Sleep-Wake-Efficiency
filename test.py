"""Test trained models (or the Always ACTIVE baseline) on a list of test episodes.

Examples:
  # the 150 test seeds at load 0.3 for the five agents of one training run (PPO: add --sample-actions)
  .venv/bin/python test.py --models results/final/training/fed-ddqn-seed13 --load 0.3 --episodes 150 --seed 91000 \
      --output results/final/tests/fed-ddqn-seed13
  # the same episodes with every SBS always ACTIVE
  .venv/bin/python test.py --baseline --load 0.3 --episodes 150 --seed 91000 --output results/final/tests/always-active
  # the final models in final-results/
  .venv/bin/python test.py --models final-results/models/fed-ppo-seed13 --sample-actions --load 0.3 --episodes 150 \
      --seed 91000 --output results/check/fed-ppo-seed13
"""
import argparse
from pathlib import Path

from dfdrl.config import NETWORK, REWARD_WEIGHTS
from dfdrl.evaluator import Evaluator, baseline_agents, fixed_load_plan, load_trained_agents, trace_plan

HERE = Path(__file__).resolve().parent


# =====================================================================================================================
# 1. Testing: build the test episodes and agents, run the Evaluator
# =====================================================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument('--models', type=Path, help='Training folder with agent-<i>.pt')
    who.add_argument('--baseline', action='store_true', help='Always ACTIVE on every SBS')
    ap.add_argument('--checkpoint-episode', type=int, default=None, help='Test agent-<i>-epNNNN.pt instead')
    ap.add_argument('--load', type=float, help='Fixed load of every test episode')
    ap.add_argument('--episodes', type=int, default=150)
    ap.add_argument('--trace', type=Path, help='Load trace CSV: one episode per row')
    ap.add_argument('--trace-rows', default='', help='Row range start:end of the trace')
    ap.add_argument('--seed', type=int, required=True, help='Simulator seed of the first test episode (k: seed + k)')
    ap.add_argument('--steps', type=int, default=0, help='Steps per episode (0 = the network value, 128)')
    ap.add_argument('--sample-actions', action='store_true', help='PPO: sample the policy instead of argmax')
    ap.add_argument('--fixed-action', type=int, default=0, choices=[0, 1, 2, 3],
                    help='With --baseline: the mode every SBS requests (0 = Always ACTIVE, 3 = always SM3)')
    ap.add_argument('--set', nargs='*', default=[],
                    help='Calibration only: override network values, e.g. ue_traffic_ref=70 packet_size_bytes=1500')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if (args.load is None) == (args.trace is None):
        ap.error('give exactly one of --load and --trace')

    network = NETWORK
    changes = {k: type(getattr(network, k))(v) for k, v in (p.split('=', 1) for p in args.set)}
    if args.steps:
        changes['steps'] = args.steps
    if changes:
        network = type(network)(**{**network.__dict__, **changes})
    plan = (trace_plan(args.trace, args.seed, network.sbs, args.trace_rows) if args.trace
            else fixed_load_plan(args.load, args.episodes, args.seed))
    agents = (baseline_agents(network.sbs, args.fixed_action) if args.baseline
              else load_trained_agents(args.models, network.sbs, args.checkpoint_episode))
    out = args.output.resolve()
    if not out.is_relative_to(HERE):
        ap.error('output must be inside the project folder')
    info = dict(models=str(args.models) if args.models else 'always-active', checkpoint_episode=args.checkpoint_episode,
                trace=str(args.trace) if args.trace else None, load=args.load)
    ok = Evaluator(network, out, REWARD_WEIGHTS, args.seed, args.sample_actions).run(agents, plan, info)
    print(('PASS' if ok else 'PARTIAL') + f': {len(plan)} test episodes -> {out}')


if __name__ == '__main__':
    main()
