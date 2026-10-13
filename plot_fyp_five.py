#!/usr/bin/env python3
"""Five research plots from real FYP DDQN training logs. Never invent missing data.

Usage: python plot_fyp_five.py overnight/mbs-training-200 [--baseline path/to/all_active.json]
An optional baseline JSON must contain total_energy_j (or sbs_energy_j + mbs_energy_j).
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('run',type=Path,help='Directory containing steps.csv, summary.json and optionally config.json')
ap.add_argument('--baseline',type=Path,help='All-ACTIVE baseline JSON with total_energy_j, same scenario/steps')
ap.add_argument('--output',type=Path,help='Output directory (default: RUN/fyp-five-graphs)')
a=ap.parse_args(); root=a.run.expanduser().resolve(); out=(a.output or root/'fyp-five-graphs').resolve();out.mkdir(parents=True,exist_ok=True)
summary=json.loads((root/'summary.json').read_text()) if (root/'summary.json').exists() else {}
config=json.loads((root/'config.json').read_text()) if (root/'config.json').exists() else {}
eps={int(e['episode']):e for e in summary.get('episodes',[]) if 'episode' in e}
rows=[]
if (root/'steps.csv').exists():
 with (root/'steps.csv').open(newline='') as f:rows=list(csv.DictReader(f))
by=defaultdict(list)
for r in rows:
 try:by[int(r['episode'])].append(r)
 except (KeyError,ValueError):pass
ids=sorted(set(eps)|set(by)); notes=[]
if not ids:raise SystemExit('No episode data in steps.csv or summary.json')

def val(d,k):
 try:
  v=float(d[k]);return v if math.isfinite(v) else float('nan')
 except (KeyError,TypeError,ValueError):return float('nan')
def weighted_sinr(ms):
 samples=[(val(m,'sinr_db'),val(m,'sinr_samples')) for m in ms]
 samples=[(v,n) for v,n in samples if math.isfinite(v) and math.isfinite(n) and n>0]
 return sum(v*n for v,n in samples)/sum(n for _,n in samples) if samples else float('nan')
def moving(v,n=10):
 return [float(np.nanmean(v[max(0,i-n+1):i+1])) if np.isfinite(v[max(0,i-n+1):i+1]).any() else float('nan') for i in range(len(v))]
def plot(filename,title,ylabel,series, xlabel='Episode (zero-based)', smooth=False):
 fig,ax=plt.subplots(figsize=(10,5.2))
 for name,y in series:
  y=np.asarray(y,dtype=float)
  if not np.isfinite(y).any():continue
  ax.plot(ids,y,label=name,alpha=.45 if smooth else .92,linewidth=1.0 if smooth else 1.8)
  if smooth:ax.plot(ids,moving(y),linewidth=2.1,label=name+' (10-episode mean)')
 ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.22);ax.legend(loc='best');fig.tight_layout();fig.savefig(out/filename,dpi=180);plt.close(fig)

# 1. SINR: sample-weighted from all logged steps if available; else end-of-episode snapshot only.
sinr=[];snapshot=False
for ep in ids:
 ms=by.get(ep,[])
 if ms and any(math.isfinite(val(m,'sinr_db')) for m in ms):sinr.append(weighted_sinr(ms))
 else:
  sinr.append(weighted_sinr(eps.get(ep,{}).get('sbs_metrics',[])));snapshot=True
plot('01_sinr.png','SINR: '+('episode-final snapshot (not full-episode average)' if snapshot else 'sample-weighted episode mean'),'SINR (dB)', [('SINR',sinr)],smooth=True)
if snapshot:notes.append('SINR uses final-step SBS snapshots for episodes lacking step-level SINR; not an episode average.')

# 2. Power: average W across time and all SBS, plus MBS only when energy is available.
# Each simulator control step is 1ms; sum power across 7 agents per step, then mean across steps.
sbs_power=[];mbs_power=[];total_power=[]
for ep in ids:
 ms=by.get(ep,[])
 if ms:
  steps=defaultdict(list)
  for m in ms:
   v=val(m,'power_w')
   if math.isfinite(v):steps[m.get('step')].append(v)
  sp=float(np.mean([sum(v) for v in steps.values()])) if steps else float('nan')
 else:
  sp=sum(val(m,'power_w') for m in eps.get(ep,{}).get('sbs_metrics',[])) if eps.get(ep,{}).get('sbs_metrics') else float('nan')
 sbs_power.append(sp)
 mb=eps.get(ep,{}).get('mbs',{})
 duration=val(eps.get(ep,{}),'steps')*.001
 en=val(mb,'modeled_energy_j')
 mp=en/duration if math.isfinite(en) and math.isfinite(duration) and duration>0 else float('nan')
 mbs_power.append(mp)
 total_power.append(sp+mp if math.isfinite(sp) and math.isfinite(mp) else float('nan'))
plot('02_power.png','Network power: '+('SBS final-step proxy / MBS episode average' if any(not by.get(e) for e in ids) else 'episode averages'),'Power (W)', [('SBS power',sbs_power),('MBS power',mbs_power),('Combined power',total_power)],smooth=True)
if any(not by.get(e) for e in ids):notes.append('SBS power is final-step only where steps.csv is missing; combining with MBS episode average is a proxy, not a synchronized measurement.')

# 3. Reward: episode rewards in summary, or sum step rewards per agent.
rewards=[]
for ep in ids:
 if ep in eps and eps[ep].get('rewards'):rewards.append(float(np.mean(eps[ep]['rewards'])))
 else:
  per=defaultdict(float)
  for r in by.get(ep,[]):
   v=val(r,'reward')
   if math.isfinite(v):per[r.get('agent')]+=v
  rewards.append(float(np.mean(list(per.values()))) if per else float('nan'))
plot('03_reward.png','Mean episode reward across DDQN agents','Mean episode reward', [('Reward',rewards)],smooth=True)

# 4. Epsilon: from actual CSV, else theoretical schedule using config (clearly labeled).
fig,ax=plt.subplots(figsize=(10,5.2)); actual=[]
for r in rows:
 x=val(r,'global_step');y=val(r,'epsilon')
 if math.isfinite(x) and math.isfinite(y):actual.append((x,y))
if actual:
 unique={int(x):y for x,y in actual}; xx=np.array(sorted(unique)); yy=np.array([unique[i] for i in xx]);ax.plot(xx,yy,label='Logged epsilon',linewidth=1.7)
else:
 horizon=int(config.get('epsilon_horizon',max(ids.__len__()*128,1)))
 total=int(summary.get('global_steps',len(ids)*int(config.get('steps',128))))
 xx=np.arange(1,total+1); yy=np.maximum(.05,1-.95*np.minimum(xx-1,horizon)/horizon)
 ax.plot(xx,yy,label='Expected schedule (not measured)',linewidth=1.7,linestyle='--')
 notes.append('Epsilon graph is reconstructed from the known linear schedule; no step-level epsilon logs supplied.')
ax.set(title='Epsilon-greedy exploration schedule',xlabel='Global training step',ylabel='Epsilon (ε)');ax.grid(alpha=.22);ax.legend();fig.tight_layout();fig.savefig(out/'04_epsilon.png',dpi=180);plt.close(fig)

# 5. QoS / energy: measured episode energy only from step-level SBS power + MBS episode energy.
# Avoid falsely labeling end-of-episode SBS power as total episode energy.
energy=[]; drop=[]
for ep in ids:
 ms=by.get(ep,[])
 bystep=defaultdict(list)
 for r in ms:
  p=val(r,'power_w')
  if math.isfinite(p):bystep[r.get('step')].append(p)
 sbs_e=sum(sum(ps)*.001 for ps in bystep.values()) if bystep else float('nan')
 mbs_e=val(eps.get(ep,{}).get('mbs',{}),'modeled_energy_j')
 energy.append(sbs_e+mbs_e if math.isfinite(sbs_e) and math.isfinite(mbs_e) else float('nan'))
 t=eps.get(ep,{}).get('simulation_totals',{})
 g=val(t,'generated');d=val(t,'dropped')
 if not math.isfinite(g):
  g=sum(val(r,'arrivals') for r in ms if math.isfinite(val(r,'arrivals')))
  d=sum(val(r,'drops') for r in ms if math.isfinite(val(r,'drops')))
 drop.append(100*d/g if g>0 and math.isfinite(d) else float('nan'))
fig,ax=plt.subplots(figsize=(9,5.7))
if a.baseline:
 base=json.loads(a.baseline.read_text());b=val(base,'total_energy_j')
 if not math.isfinite(b):b=val(base,'sbs_energy_j')+val(base,'mbs_energy_j')
 if not math.isfinite(b) or b<=0:raise SystemExit('Baseline must include positive total_energy_j or sbs_energy_j + mbs_energy_j')
 savings=[100*(b-e)/b if math.isfinite(e) else float('nan') for e in energy]
 ax.scatter(savings,drop,c=ids,cmap='viridis',s=30,alpha=.8);ax.set_xlabel('Energy saving vs all-ACTIVE (%)');
 notes.append('Baseline must match topology, load, traffic, step duration and power model. The script does not validate matching configurations automatically.')
else:
 ax.scatter(energy,drop,c=ids,cmap='viridis',s=30,alpha=.8);ax.set_xlabel('Total modeled episode energy (J)')
 notes.append('Energy saving (%) is NOT calculated: no all-ACTIVE baseline supplied. Scatter uses actual modeled episode energy instead.')
ax.axhline(5,linestyle='--',color='crimson',label='5% drop-rate reference')
if not np.isfinite(energy).any():
 ax.text(.5,.5,'Full steps.csv required for episode energy\nNo fabricated energy-saving values',transform=ax.transAxes,ha='center',va='center',fontsize=13,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
ax.set(title='Energy versus QoS (packet drop rate)',ylabel='Dropped / generated (%)');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'05_energy_vs_qos.png',dpi=180);plt.close(fig)
if not np.isfinite(energy).any():notes.append('Episode energy unavailable without steps.csv; energy–QoS scatter is empty rather than fabricating energy values.')
(out/'PLOT_NOTES.txt').write_text('\n'.join(notes)+'\n')
print('Created five plots in',out)
for f in sorted(out.glob('*.png')):print(' ',f.name)
for n in notes:print('NOTE:',n)
