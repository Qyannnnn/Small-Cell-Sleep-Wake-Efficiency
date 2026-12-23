"""Make the user layout of the final network: layouts/ue_positions.csv (50 indoor users, 10 per SBS).

The five SBSs lie on a 100 m circle around the MBS at (0, 0), SBS 1 at the top, then anticlockwise every 72 degrees.
Every SBS gets the same 10-user pattern (distances 10 to 50 m from its SBS, alternating left and right of the
MBS-SBS line), rotated with its SBS, so all five cells are identical.
Usage: python3 layouts/make_layout.py
"""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'ue_positions.csv'
RING_M = 100.0                                # SBS distance from the MBS (m)
SBS_DEG = [90 + 72 * k for k in range(5)]     # SBS 1 at the top, then anticlockwise

# ---- the 10-user pattern of SBS 1: user positions (x, y) in m; SBS 1 is at (0, 100) ----
SBS1_USERS = [(0.00, 150.00), (-26.78, 136.85), (24.15, 133.25), (-34.89, 111.31), (30.66, 109.94),
              (-26.44, 91.39), (22.17, 92.77), (-11.08, 84.70), (8.52, 88.30), (0.00, 90.00)]
pattern = [(x, y - RING_M) for x, y in SBS1_USERS]     # offsets from SBS 1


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


# ---- check: every user is nearest to its own SBS ----
sbs_xy = [(RING_M * math.cos(math.radians(d)), RING_M * math.sin(math.radians(d))) for d in SBS_DEG]
for row in out:
    d = [math.hypot(float(row[3]) - sx, float(row[4]) - sy) for sx, sy in sbs_xy]
    assert d.index(min(d)) == row[1] - 1, row

with open(OUT, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['ue', 'sbs', 'distance_m', 'x_m', 'y_m', 'distance_to_mbs_m'])
    w.writerows(out)
print(f'{OUT.name}: {len(out)} users, 10 per SBS')
