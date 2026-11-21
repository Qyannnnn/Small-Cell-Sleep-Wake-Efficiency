#!/usr/bin/env python3
"""Round 2 SINR calibration summary: SINR PER USER (42 UEs), its classes, and where the drops are.

Per UE: the simulator's own end-of-episode line "UE_SUMMARY ue= sbs= sinr_db= delivered= dropped=" (simulator-<ep>.stderr;
SINR = mean linear SINR of that UE over the episode). The 2 episodes are averaged in linear terms.
Network SINR = mean of the 42 UE values in dB (the "global average SINR" style of the previous student's report).
Classes: excellent >= 20 dB, good 13-20, fair 0-13, poor < 0.
(The NR diagnostics option crashes on the MBS-offload layout, so it is not used.)
Usage : .venv/bin/python results/calibration-v21-sinr2_20261112-1030/summarise.py [folder]   (default: this folder)
Output: summary_per_ue.txt and per_ue.csv in that folder
"""
import csv
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
CLASSES = [('excellent', 20, 1e9), ('good', 13, 20), ('fair', 0, 13), ('poor', -1e9, 0)]
UE_LINE = re.compile(r'UE_SUMMARY ue=(\d+) sbs=(\d+) sinr_db=(-?[\d.]+) delivered=(\d+) dropped=(\d+)')


# ---- 1. Per-UE SINR and drops of one run folder ----
# One UE_SUMMARY line per UE per episode; -999 = no SINR sample in that episode (skipped).
def per_ue(d):
    lin, drops = defaultdict(list), defaultdict(int)
    for f in sorted(d.glob('simulator-*.stderr')):
        for m in UE_LINE.finditer(f.read_text()):
            ue, db, dropped = int(m.group(1)), float(m.group(3)), int(m.group(5))
            if db > -900:
                lin[ue].append(10 ** (db / 10))
            drops[ue] += dropped
    sinr = {u: 10 * math.log10(st.mean(v)) for u, v in lin.items()}
    return sinr, drops, {}


# ---- 2. Network totals from steps.csv (same as round 1) ----
def totals(d):
    rows = list(csv.DictReader(open(d / 'steps.csv')))
    drops = sum(float(r['drops']) for r in rows)
    deliv = sum(float(r['delivered_packets']) for r in rows)
    return 100 * drops / max(1, deliv + drops), st.mean(float(r['power_w']) for r in rows)


# ---- 3. Table + per-UE csv ----
lines = ['v21 SINR calibration round 2: Always ACTIVE, seed 90000, 2 episodes per load, SINR per UE (42 UEs).',
         'Network SINR = mean over UEs of each UE mean SINR (dB). Classes: excellent >= 20, good 13-20, fair 0-13, poor < 0.',
         '', f"{'setting':16s}{'load':>5s}{'net SINR':>9s}{'UE min':>7s}{'p10':>6s}{'p50':>6s}{'p90':>6s}"
         f"{'exc':>5s}{'good':>5s}{'fair':>5s}{'poor':>5s}{'drop %':>8s}{'power W':>8s}  worst UEs (SINR dB / drops)"]
out_rows, seen_events = [], set()
for d in sorted(p for p in HERE.iterdir() if p.is_dir() and (p / 'steps.csv').exists()):
    name, load = d.name.rsplit('-l', 1)
    sinr, drops, events = per_ue(d)
    seen_events |= set(events)
    if not sinr:
        lines.append(f'{name:16s}{load:>5s}  (no per-UE SINR samples)')
        continue
    v = sorted(sinr.values())
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    cnt = {c: sum(lo <= x < hi for x in v) for c, lo, hi in CLASSES}
    drop, power = totals(d)
    worst = sorted(sinr, key=sinr.get)[:3]
    lines.append(f"{name:16s}{load:>5s}{st.mean(v):9.1f}{v[0]:7.1f}{q(.1):6.1f}{q(.5):6.1f}{q(.9):6.1f}"
                 f"{cnt['excellent']:5d}{cnt['good']:5d}{cnt['fair']:5d}{cnt['poor']:5d}{drop:8.2f}{power:8.2f}  "
                 + ', '.join(f'U{u + 1} {sinr[u]:.0f}/{drops[u]}' for u in worst))
    out_rows += [dict(setting=name, load=load, ue=u + 1, sinr_db=round(s, 2), drops=drops[u]) for u, s in sorted(sinr.items())]

(HERE / 'summary_per_ue.txt').write_text('\n'.join(lines) + '\n')
with open(HERE / 'per_ue.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['setting', 'load', 'ue', 'sinr_db', 'drops'])
    w.writeheader()
    w.writerows(out_rows)
print('\n'.join(lines))
