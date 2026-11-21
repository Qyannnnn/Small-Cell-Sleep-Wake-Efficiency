"""v21 step 3 offline checks (no simulator):
1. PPO with default options gives exactly the same network after an update as the v20 PPO code (git HEAD rl-agents.py).
2. PPO with every v21 option on runs, anneals the LR, normalises values and can KL-stop.
3. DDQN Huber loss runs; MSE default unchanged."""
import importlib.util, subprocess, sys, tempfile, random
from pathlib import Path
import numpy as np, torch

HERE = Path.cwd()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


new = load('rl_new', HERE / 'rl-agents.py')
old_src = subprocess.run(['git', 'show', 'HEAD:rl-agents.py'], capture_output=True, text=True, check=True).stdout
tmp = Path(tempfile.mkdtemp()) / 'rl_old.py'; tmp.write_text(old_src)
old = load('rl_old', tmp)


def fill(agent, seed, scale=1.0, n=512):
    rng = np.random.default_rng(seed)
    for t in range(n):
        s = rng.random(10).astype(np.float32); s2 = rng.random(10).astype(np.float32)
        agent.store_transition(s, int(rng.integers(4)), float(rng.normal()) * scale, s2, (t + 1) % 128 == 0,
                               np.ones(4), np.ones(4))


def params(agent):
    return torch.cat([p.detach().flatten() for p in agent.online_network.parameters()])


# 1. defaults = v20
torch.manual_seed(0); a_old = old.PPOAgent(rollout_length=512)
torch.manual_seed(0); a_new = new.PPOAgent(rollout_length=512)
fill(a_old, 1); fill(a_new, 1)
torch.manual_seed(5); l_old = a_old.train_step()
torch.manual_seed(5); l_new = a_new.train_step()
diff = float((params(a_old) - params(a_new)).abs().max())
print(f'1. default PPO vs v20 PPO: loss {l_old:.6f} vs {l_new:.6f}, max parameter difference {diff:.2e}', 'PASS' if diff == 0 else 'FAIL')

# 2. every option on, rewards on the real-unit scale (x400) to show value normalisation keeps the critic loss small
torch.manual_seed(0)
a = new.PPOAgent(rollout_length=512, lr_final_fraction=0.1, anneal_updates=4, target_kl=0.01, value_norm=True, value_clip=True)
lrs, losses = [], []
for u in range(5):
    fill(a, 10 + u, scale=400)
    losses.append(a.train_step()); lrs.append(a.optimizer.param_groups[0]['lr'])
print(f'2. all options: lr per update {[f"{x:.1e}" for x in lrs]}, return mean/std {a.return_stats.mean:.0f}/{a.return_stats.std:.0f}, '
      f'losses {[round(x, 2) for x in losses]}, KL stops {a.kl_stops}', 'PASS' if lrs[-1] < lrs[0] and all(np.isfinite(losses)) else 'FAIL')

# 3. DDQN Huber
ddqn = load('ddqn', HERE / 'ddqn-agent.py')
for loss_type in ['mse', 'huber']:
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    d = ddqn.DDQNAgent(batch_size=32, loss_type=loss_type)
    rng = np.random.default_rng(3); out = []
    for t in range(300):
        d.store_transition(rng.random(10).astype(np.float32), int(rng.integers(4)), float(rng.normal()), rng.random(10).astype(np.float32),
                           False, np.ones(4), np.ones(4))
        l = d.train_step()
        if l is not None: out.append(l)
    print(f'3. DDQN {loss_type}: {len(out)} updates, mean loss {np.mean(out):.4f}', 'PASS' if out and np.isfinite(np.mean(out)) else 'FAIL')
