# v22 layout (user decision 24 Nov 2026): every SBS gets 10 users, 50 in total.
#
# In the v21 layout (v21-ue-positions-50m.csv), SBS 1, 2 and 3 already hold the SAME 10-user pattern, rotated around
# the MBS by 72 degrees per SBS: distances 10, 14.4, ..., 50 m from the SBS, alternating left and right of the
# MBS-SBS line. v22 gives SBS 4 and SBS 5 that same pattern too, so all five cells are identical. SBS 1-3 keep their
# exact v21 positions.
#
# Usage: python3 make-v22-layout.py   -> v22-ue-positions-10x5.csv next to this file

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'v21-ue-positions-50m.csv'
OUT = HERE / 'v22-ue-positions-10x5.csv'
RING_M = 100.0          # SBSs lie on a 100 m circle around the MBS at (0, 0)
SBS_DEG = [90 + 72 * k for k in range(5)]   # SBS 1 at the top, then anticlockwise


# ---- SBS 1 pattern from v21: user offsets relative to SBS 1 ----

rows = list(csv.DictReader(open(SRC)))
sbs1 = (0.0, RING_M)
pattern = [(float(r['x_m']) - sbs1[0], float(r['y_m']) - sbs1[1]) for r in rows if r['sbs'] == '1']
assert len(pattern) == 10


# ---- rotate the pattern to every SBS ----

def rotate(x, y, deg):
    a = math.radians(deg)
    return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)


out, ue = [], 1
for k, deg in enumerate(SBS_DEG):
    sx, sy = RING_M * math.cos(math.radians(deg)), RING_M * math.sin(math.radians(deg))
    for dx, dy in pattern:
        rx, ry = rotate(dx, dy, deg - 90)
        x, y = sx + rx, sy + ry
        out.append([ue, k + 1, f'{math.hypot(rx, ry):.2f}', f'{x:.2f}', f'{y:.2f}', f'{math.hypot(x, y):.2f}'])
        ue += 1


# ---- check: SBS 1-3 must match v21 (to 0.05 m), every user is nearest its own SBS ----

old = {int(r['ue']): (float(r['x_m']), float(r['y_m'])) for r in rows}
for row in out[:30]:
    ox, oy = old[row[0]]
    assert abs(float(row[3]) - ox) < 0.05 and abs(float(row[4]) - oy) < 0.05, row
sbs_xy = [(RING_M * math.cos(math.radians(d)), RING_M * math.sin(math.radians(d))) for d in SBS_DEG]
for row in out:
    d = [math.hypot(float(row[3]) - sx, float(row[4]) - sy) for sx, sy in sbs_xy]
    assert d.index(min(d)) == row[1] - 1, row

with open(OUT, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['ue', 'sbs', 'distance_m', 'x_m', 'y_m', 'distance_to_mbs_m'])
    w.writerows(out)
print(f'{OUT.name}: {len(out)} users, 10 per SBS; SBS 1-3 identical to v21')
