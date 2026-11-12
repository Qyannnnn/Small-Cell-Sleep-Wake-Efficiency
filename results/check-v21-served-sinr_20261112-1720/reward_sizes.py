"""v21 reward step: real sizes of the reward ingredients per SBS per 1 ms step, Always ACTIVE vs all asleep (SM3),
env v21 (MBS 43 dBm), seed 90000, 1 episode per run (check-v21-served-sinr_20261112-1720, parts 3-4).

Ingredients (real units): power saved W = 22.7 - P (P_active 22.7 W, CP2), throughput Mbps = delivered packets x 1200 B
x 8 / 1 ms, drops = packets dropped this step, delay ms = mean delay of the packets delivered this step (steps with
deliveries only), switches = 1 if a mode change starts. Shown: mean and p95 over all SBS-steps (steps 1-128)."""
import csv, sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
P_ACTIVE, MBIT_PER_PACKET_MS = 22.7, 1200 * 8 / 1e3  # 1 packet per 1 ms step = 9.6 Mbps

lines = [__doc__, '', f'{"run":20s} {"saved W":>14s} {"Mbps":>14s} {"drops/step":>14s} {"delay ms":>14s} {"switches/step":>13s} {"drop %":>7s}',
         f'{"":20s} {"mean   p95":>14s} {"mean   p95":>14s} {"mean   p95":>14s} {"mean   p95":>14s}']
for d in sorted(out.glob('mbs43-action*/')):
    rows = list(csv.DictReader(open(d / 'steps.csv')))
    saved = np.array([P_ACTIVE - float(r['power_w']) for r in rows])
    mbps = np.array([float(r['delivered_packets']) * MBIT_PER_PACKET_MS for r in rows])
    drops = np.array([float(r['drops']) for r in rows])
    delay = np.array([1e3 * float(r['delivered_delay_sum_s']) / float(r['delivered_packets']) for r in rows if float(r['delivered_packets']) > 0])
    sw = np.array([float(r['switch_initiated']) for r in rows])
    arr = sum(float(r['arrivals']) for r in rows)
    f = lambda a: f'{a.mean():6.2f} {np.percentile(a, 95):6.2f}' if len(a) else '     -      -'
    lines.append(f'{d.name:20s} {f(saved)} {f(mbps)} {f(drops)} {f(delay)} {sw.mean():13.4f} {100 * drops.sum() / max(arr, 1):7.2f}')
text = '\n'.join(lines); print(text); (out / 'reward_sizes.txt').write_text(text + '\n')
