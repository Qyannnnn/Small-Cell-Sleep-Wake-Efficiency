#!/usr/bin/env python3
"""Summary of the v21 SINR calibration: SINR classes, drop, power and delay per radio setting and load.

SINR classes (supervisor, 10 Nov 2026): excellent >= 20 dB, good 13-20, fair 0-13, poor < 0.
SINR value = the logged per-SBS-step SINR (mean linear SINR over that SBS's UEs, in dB), steps with SINR samples only.
Usage : .venv/bin/python results/calibration-v21-sinr_20261111-1220/summarise.py
Output: summary.txt next to this script
"""
import csv
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---- 1. One run folder -> SINR spread, class shares, QoS ----
def one(d):
    rows = list(csv.DictReader(open(d / 'steps.csv')))
    s = sorted(float(r['sinr_db']) for r in rows
               if r['sinr_db'] not in ('', 'nan') and float(r['sinr_samples'] or 0) > 0)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    share = lambda lo, hi: 100 * sum(lo <= x < hi for x in s) / len(s)
    arr = sum(float(r['arrivals']) for r in rows)
    drops = sum(float(r['drops']) for r in rows)
    deliv = sum(float(r['delivered_packets']) for r in rows)
    delay = 1000 * sum(float(r['delivered_delay_sum_s']) for r in rows) / max(1, deliv)
    return dict(n=len(s), p10=q(.1), p50=q(.5), p90=q(.9), exc=share(20, 1e9), good=share(13, 20), fair=share(0, 13),
                poor=share(-1e9, 0), drop=100 * drops / max(1, deliv + drops), power=st.mean(float(r['power_w']) for r in rows),
                delay=delay)


# ---- 2. Table over all finished runs ----
lines = ['v21 SINR calibration, Always ACTIVE, seed 90000, 2 episodes per load (per-SBS-step SINR).',
         'Classes: excellent >= 20 dB, good 13-20, fair 0-13, poor < 0.', '',
         f"{'setting':16s}{'load':>5s}{'SINR p10':>9s}{'p50':>7s}{'p90':>7s}{'exc %':>7s}{'good %':>7s}{'fair %':>7s}"
         f"{'poor %':>7s}{'drop %':>8s}{'power W':>8s}{'delay ms':>9s}"]
for d in sorted(p for p in HERE.iterdir() if p.is_dir() and (p / 'steps.csv').exists()):
    name, load = d.name.rsplit('-l', 1)
    try:
        m = one(d)
    except (ZeroDivisionError, ValueError, IndexError):
        lines.append(f'{name:16s}{load:>5s}  (no SINR samples / unfinished)')
        continue
    lines.append(f"{name:16s}{load:>5s}{m['p10']:9.1f}{m['p50']:7.1f}{m['p90']:7.1f}{m['exc']:7.0f}{m['good']:7.0f}"
                 f"{m['fair']:7.0f}{m['poor']:7.0f}{m['drop']:8.2f}{m['power']:8.2f}{m['delay']:9.2f}")
(HERE / 'summary.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
