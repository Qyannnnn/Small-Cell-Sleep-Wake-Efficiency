"""v21 reward step, PROPOSAL 2 preview (user 12 Nov: wants about -100 to +300/400) (nothing in the simulator uses this yet).

Reward per SBS per 1 ms step in real units:
  r = kE * W saved + kR * Mbps - kL * % packets dropped - kD * delay ms - kC * switches
Multiplier = importance (CP2 weights E 1, R 2, L 3, D 2, C 0.2) x 400 / full size of the ingredient, full sizes = the
CP2 references, which match the measured p95s (reward_sizes.txt): 22.7 W, 26 Mbps, 50 ms, 1 switch.
Loss uses the same rule (full size 100% dropped); the 5% break-even of proposal 1 made drops too strong (range -400..+100).
Shown: mean per-step reward over the episode (what the training graphs plot), and the share of each term."""
import csv, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
kE, kR, kD, kC = 1 * 400 / 22.7, 2 * 400 / 26, 2 * 400 / 50, 0.2 * 400
kL = 3 * 400 / 100                                                             # importance 3 x 400 / 100%
P_ACTIVE, MBIT_PER_PACKET_MS = 22.7, 1200 * 8 / 1e3

lines = [__doc__, f'multipliers: kE {kE:.2f}/W  kR {kR:.2f}/Mbps  kL {kL:.2f}/% dropped  kD {kD:.2f}/ms  kC {kC:.0f}/switch', '',
         f'{"run":20s} {"reward":>8s} {"+E":>7s} {"+R":>7s} {"-L":>7s} {"-D":>7s} {"-C":>6s}   old CP2 reward']
for d in sorted(out.glob('mbs43-action*/')):
    rows = list(csv.DictReader(open(d / 'steps.csv')))
    E = np.mean([kE * (P_ACTIVE - float(r['power_w'])) for r in rows])
    R = np.mean([kR * float(r['delivered_packets']) * MBIT_PER_PACKET_MS for r in rows])
    L = np.mean([kL * 100 * float(r['loss_component']) for r in rows])          # CP2 L = drops / (served + drops)
    D = np.mean([kD * 50 * float(r['delay']) for r in rows])                     # CP2 D = delay / 50 ms
    C = np.mean([kC * float(r['switch_initiated']) for r in rows])
    old = np.mean([float(r['reward']) for r in rows])
    lines.append(f'{d.name:20s} {E + R - L - D - C:8.1f} {E:7.1f} {R:7.1f} {-L:7.1f} {-D:7.1f} {-C:6.2f}   {old:6.3f}')
text = '\n'.join(lines); print(text); (out / 'reward_preview2.txt').write_text(text + '\n')
