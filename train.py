"""Train one DF-DRL-ASM configuration: five SBS agents of one kind, federated or independent.

Examples:
  .venv/bin/python train.py --algo ddqn --output results/demo/fed-ddqn-seed13 --seed 13
  .venv/bin/python train.py --algo ppo --independent --episodes 1000 --output results/demo/ind-ppo-seed13
  .venv/bin/python train.py --algo qlearning --hyper alpha_power=0.7 q_init=40 --output ...

Hyperparameters are given as name=value pairs (the agent's constructor arguments, see dfdrl/agents/*.py); anything not
given keeps the agent's default.
"""
import argparse
import ast
from pathlib import Path

from dfdrl.config import NETWORKS, TrainConfig
from dfdrl.trainer import Trainer

HERE = Path(__file__).resolve().parent


# =====================================================================================================================
# 1. Reading the command line
# =====================================================================================================================

def parse_hyper(pairs):
    """['lr=0.001', 'hidden=[64,64]'] -> {'lr': 0.001, 'hidden': [64, 64]}"""
    out = {}
    for p in pairs or []:
        key, value = p.split('=', 1)
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


# =====================================================================================================================
# 2. Training: build the settings and run the Trainer
# =====================================================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--network', choices=sorted(NETWORKS), default='v22')
    ap.add_argument('--algo', choices=['ddqn', 'ppo', 'qlearning'], required=True)
    ap.add_argument('--independent', action='store_true', help='No FedAvg: every agent learns only from its own SBS')
    ap.add_argument('--seed', type=int, default=13)
    ap.add_argument('--episodes', type=int, default=TrainConfig.episodes)
    ap.add_argument('--steps', type=int, default=0, help='Steps per episode (0 = the network value, 128)')
    ap.add_argument('--load-low', type=float, default=TrainConfig.load_low)
    ap.add_argument('--load-high', type=float, default=TrainConfig.load_high)
    ap.add_argument('--fedavg-interval', type=int, default=TrainConfig.fedavg_interval)
    ap.add_argument('--epsilon-horizon', type=int, default=TrainConfig.epsilon_horizon)
    ap.add_argument('--warmup-active-episodes', type=int, default=TrainConfig.warmup_active_episodes)
    ap.add_argument('--explore-active-prob', type=float, default=TrainConfig.explore_active_prob)
    ap.add_argument('--checkpoint-every', type=int, default=TrainConfig.checkpoint_every)
    ap.add_argument('--no-transitions', action='store_true', help='Do not write transitions.jsonl (saves disk)')
    ap.add_argument('--hyper', nargs='*', default=[], help='Agent hyperparameters as name=value')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--resume', action='store_true', help='Continue from <output>/resume.pt if it exists')
    ap.add_argument('--max-wall-seconds', type=float, default=None)
    args = ap.parse_args()

    network = NETWORKS[args.network]
    if args.steps:
        network = type(network)(**{**network.__dict__, 'steps': args.steps})
    train = TrainConfig(algo=args.algo, federated=not args.independent, seed=args.seed, episodes=args.episodes,
                        load_low=args.load_low, load_high=args.load_high, fedavg_interval=args.fedavg_interval,
                        epsilon_horizon=args.epsilon_horizon, warmup_active_episodes=args.warmup_active_episodes,
                        explore_active_prob=args.explore_active_prob, checkpoint_every=args.checkpoint_every,
                        log_transitions=not args.no_transitions, hyper=parse_hyper(args.hyper))
    out = args.output.resolve()
    if not out.is_relative_to(HERE):
        ap.error('output must be inside the project folder')
    result = Trainer(network, train, out, resume=args.resume, max_wall_seconds=args.max_wall_seconds).run()
    print(f"{result['status']}: {result['global_steps']} steps, {result['fedavg_rounds']} FedAvg rounds -> {out}")


if __name__ == '__main__':
    main()
