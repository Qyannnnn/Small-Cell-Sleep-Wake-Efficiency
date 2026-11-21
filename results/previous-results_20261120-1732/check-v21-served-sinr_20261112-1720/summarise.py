# Summarise a served-SINR check: per run, SBS-link state SINR vs served SINR (network = UE-weighted), drop, power.
import csv, sys, glob, re
from pathlib import Path
out = Path(sys.argv[1]); lines = []
lines.append(f'{"run":10s} {"state SINR dB":>13s} {"served SINR dB":>14s} {"served UEs":>10s} {"drop %":>7s} {"SBS power W":>11s}  per-UE MBS-link SINR dB (p10/p50/p90)')
for d in sorted(out.glob("*action*/")):
    rows = list(csv.DictReader(open(d / 'steps.csv')))
    st = [float(r['sinr_db']) for r in rows if r['sinr_db'] not in ('', 'None') and float(r['sinr_samples'] or 0) > 0]
    num = den = 0
    for r in rows:
        if r['served_sinr_db'] not in ('', 'None'):
            num += float(r['served_sinr_db']) * int(r['served_ues']); den += int(r['served_ues'])
    steps = len({(r['episode'], r['step']) for r in rows})
    drops = sum(float(r['drops']) for r in rows); arr = sum(float(r['arrivals']) for r in rows)
    power = sum(float(r['power_w']) for r in rows) / steps
    mbs = []
    for f in d.glob('simulator-*.stderr'):
        mbs += [float(m) for m in re.findall(r'mbs_sinr_db=(-?[\d.]+)', f.read_text()) if float(m) > -900]
    mbs.sort(); pick = lambda q: f'{mbs[int(q * (len(mbs) - 1))]:.1f}' if mbs else '-'
    lines.append(f'{d.name:10s} {sum(st) / len(st) if st else float("nan"):13.1f} {num / den if den else float("nan"):14.1f} '
                 f'{den / steps:10.1f} {100 * drops / max(1, arr):7.2f} {power:11.2f}  {len(mbs)} UEs: {pick(.1)}/{pick(.5)}/{pick(.9)}')
text = '\n'.join(lines); print(text); (out / 'summary.txt').write_text(text + '\n')
