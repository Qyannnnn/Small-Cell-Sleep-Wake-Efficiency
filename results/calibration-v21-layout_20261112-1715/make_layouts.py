#!/usr/bin/env python3
"""v21 candidate layouts: the v19 users pulled closer to their own SBS, same direction, same users per SBS.

Why: in the SINR calibration the users beyond ~50 m become very weak once SINR is realistic (1x1 antenna, indoor
walls) and use up their cell's airtime, so even Always ACTIVE drops > 5%. Distance d (10-100 m) is mapped linearly to
10..max_m: d' = 10 + (d - 10) * (max_m - 10) / 90. SBS positions are the simulator's 5-SBS pentagon (100 m from the MBS).
Usage : .venv/bin/python results/calibration-v21-layout_20261112-1715/make_layouts.py
Output: layouts/v21-ue-positions-50m.csv, layouts/v21-ue-positions-60m.csv (same columns as v19)
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'layouts' / 'v19-ue-positions.csv'


# ---- 1. SBS positions, exactly as fyp-nr-train.cc places them (numSbs = 5, sbsRing = 100) ----
def sbs_xy(i):
    a = math.pi * (0.5 + 2.0 * i / 5.0)
    return 100 * math.cos(a), 100 * math.sin(a)


# ---- 2. Pull every user in along its own direction ----
# The simulator checks |file distance - real distance| <= 0.5 m, so distance_m is recomputed from x, y.
rows = list(csv.DictReader(open(SRC)))
for max_m in (50, 60):
    out = []
    for r in rows:
        sx, sy = sbs_xy(int(r['sbs']) - 1)
        x, y, d = float(r['x_m']), float(r['y_m']), float(r['distance_m'])
        new_d = 10 + (d - 10) * (max_m - 10) / 90
        nx, ny = sx + (x - sx) * new_d / d, sy + (y - sy) * new_d / d
        out.append(dict(ue=r['ue'], sbs=r['sbs'], distance_m=f'{math.hypot(nx - sx, ny - sy):.2f}',
                        x_m=f'{nx:.2f}', y_m=f'{ny:.2f}', distance_to_mbs_m=f'{math.hypot(nx, ny):.2f}'))
    dst = ROOT / 'layouts' / f'v21-ue-positions-{max_m}m.csv'
    with open(dst, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(out)
    print(dst.name, 'distances', min(float(o['distance_m']) for o in out), '-', max(float(o['distance_m']) for o in out))
