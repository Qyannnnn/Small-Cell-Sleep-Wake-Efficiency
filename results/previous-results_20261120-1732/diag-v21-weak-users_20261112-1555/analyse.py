#!/usr/bin/env python3
"""Per-UE link analysis of the weak-user diagnostic: SINR, MCS, block errors, retransmissions, packets lost.

Reads <run>/nr-episode-0-tb.csv (one row per received transport block: mcs, rv = retransmission number, corrupt,
tbler, cqi, sinr) and nr-episode-0-packets.csv (offered / rx_on_time / expiry per packet).
Usage : .venv/bin/python results/diag-v21-weak-users_20261112-1555/analyse.py
Output: analysis.txt next to this script
"""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---- 1. One run -> per-UE link statistics ----
# Only TBs on the UE's own SBS (the MBS link is a second device and not used by Always ACTIVE).
def analyse(run):
    tb = defaultdict(list)
    for r in csv.DictReader(open(HERE / run / 'nr-episode-0-tb.csv')):
        tb[int(r['ue'])].append(r)
    pk = defaultdict(lambda: defaultdict(int))
    for r in csv.DictReader(open(HERE / run / 'nr-episode-0-packets.csv')):
        pk[int(r['ue'])][r['event']] += 1
    out = []
    for ue, rows in sorted(tb.items()):
        lin = [float(r['sinr_linear']) for r in rows if float(r['sinr_linear']) > 0]
        mcs = [int(r['mcs']) for r in rows]
        out.append(dict(ue=ue + 1, sbs=int(rows[0]['sbs']) + 1, sinr=10 * math.log10(st.mean(lin)) if lin else float('nan'),
                        tbs=len(rows), mcs_mean=st.mean(mcs), mcs_first=mcs[0], mcs_last=mcs[-1],
                        corrupt=100 * sum(r['corrupt'] == '1' for r in rows) / len(rows),
                        retx=100 * sum(int(r['rv']) > 0 for r in rows) / len(rows),
                        cqi_mean=st.mean(int(r['cqi']) for r in rows),
                        bytes=sum(int(r['tb_bytes']) for r in rows if r['corrupt'] == '0'),
                        offered=pk[ue]['offered'], ok=pk[ue]['rx_on_time'], late=pk[ue]['rx_late'], expiry=pk[ue]['expiry']))
    return out


# ---- 2. Table per run, weakest users first ----
lines = []
for run in ['ref', 'ant1-in80']:
    rows = sorted(analyse(run), key=lambda r: r['sinr'])
    lines += [f'== {run} (Always ACTIVE, load 0.5, 1 episode)',
              f"{'UE':>4s}{'SBS':>4s}{'SINR dB':>8s}{'TBs':>6s}{'MCS mean':>9s}{'first':>6s}{'last':>5s}{'CQI':>5s}"
              f"{'TB err %':>9s}{'reTx %':>7s}{'offered':>8s}{'on time':>8s}{'expired':>8s}"]
    for r in rows:
        lines.append(f"{r['ue']:4d}{r['sbs']:4d}{r['sinr']:8.1f}{r['tbs']:6d}{r['mcs_mean']:9.1f}{r['mcs_first']:6d}{r['mcs_last']:5d}"
                     f"{r['cqi_mean']:5.1f}{r['corrupt']:9.1f}{r['retx']:7.1f}{r['offered']:8d}{r['ok']:8d}{r['expiry']:8d}")
    lines.append('')
(HERE / 'analysis.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
