"""Numbers for the doc tables (v9, both arms) in the v6 table format; saved into final-v9-wl3/analysis/doc_tables.txt"""
import csv, json, statistics as st, sys
from pathlib import Path
R = Path('/home/saman/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge/results')
out = []
p = lambda *a: out.append(' '.join(str(x) for x in a))
for F in ['final-v9-wl3_20261019-1120', 'final-v9-wl6_20261019-1120']:
    p('=====', F)
    ev = list(csv.DictReader(open(R / F / 'csv/evaluation_by_seed.csv')))
    ov = {r['method']: r for r in csv.DictReader(open(R / F / 'csv/comparison_overview.csv'))}
    p('Table 7: method | saving mean±sd (seeds) | drop mean±sd | worst | loads ok | delay | switches')
    for m in ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']:
        seeds = sorted({r['seed'] for r in ev if r['method'] == m})
        sv = [st.mean(float(r['sbs_energy_saving_pct']) for r in ev if r['method'] == m and r['seed'] == s and r['load'] in ('0.1', '0.3', '0.5', '1')) for s in seeds]
        dr = [100 * st.mean(float(r['drop_rate']) for r in ev if r['method'] == m and r['seed'] == s and r['load'] in ('0.1', '0.3', '0.5', '1')) for s in seeds]
        o = ov[m]
        p(f"  {m:14s} {st.mean(sv):.1f} ± {st.stdev(sv):.1f} | {st.mean(dr):.1f} ± {st.stdev(dr):.1f} | {float(o['worst_drop']):.1f} | {o['loads_ok']} | {float(o['delay']):.1f} | {float(o['sw']):.0f}   seed savings {[round(x) for x in sv]}")
    by = list(csv.DictReader(open(R / F / 'csv/comparison_by_load.csv')))
    for l in ['1.5', '2']:
        p('  load', l, {r['method']: r['drop_pct_mean'] for r in by if r['load'] == l})
    ms = list(csv.DictReader(open(R / F / 'csv/milan_summary.csv')))
    mb = list(csv.DictReader(open(R / F / 'csv/milan_by_seed.csv')))
    p('Table 8: method | SBS saving (range daily) | net saving | drop (range) | slots>5% | seed-sd of week saving')
    for m in ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']:
        d = [r for r in ms if r['method'] == m]
        sv = [float(r['sbs_energy_saving_pct_mean']) for r in d]; dr = [100 * float(r['drop_rate_mean']) for r in d]
        seeds = sorted({r['seed'] for r in mb if r['method'] == m})
        wk = [st.mean(float(r['sbs_energy_saving_pct']) for r in mb if r['method'] == m and r['seed'] == s) for s in seeds]
        o = ov[m]
        p(f"  {m:14s} {st.mean(sv):.0f} ({min(sv):.0f}–{max(sv):.0f}) | {float(o['m_net']):.0f} | {st.mean(dr):.1f} ({min(dr):.1f}–{max(dr):.1f}) | {float(o['m_slots']):.0f} | sd {st.stdev(wk) if len(wk) > 1 else 0:.1f}   by day sav {[round(x) for x in sv]}")
        p('     days:', [r['day'][5:] for r in d])
    # night power at Milan
    sl = list(csv.DictReader(open(R / F / 'csv/milan_by_slot.csv')))
    for m in ['fed-ddqn', 'fed-ppo', 'always-active']:
        night = [float(r['sbs_power_w']) for r in sl if r['method'] == m and r['time'][11:13] in ('02', '03', '04')]
        aft = [float(r['sbs_power_w']) for r in sl if r['method'] == m and r['time'][11:13] in ('14', '15')]
        p(f'  {m} SBS power 02-05h {st.mean(night):.1f} W, 14-16h {st.mean(aft):.1f} W')
for g in ['grid-v9-wl3_20261019-1120', 'grid-v9-wl6_20261019-1120']:
    p('=====', g); p((R / g / 'ranking.txt').read_text())
cfg = json.loads(next((R / 'grid-v9-fair_20261019-1120').rglob('train/config.json')).read_text())
p('grid episodes', cfg.get('episodes'))
txt = '\n'.join(out); print(txt)
(R / 'final-v9-wl3_20261019-1120/analysis/doc_tables.txt').write_text(txt + '\n')
