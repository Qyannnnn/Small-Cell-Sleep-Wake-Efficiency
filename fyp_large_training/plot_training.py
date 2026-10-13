#!/usr/bin/env python3
"""Plot real training CSVs and simulator final snapshots; no synthetic data."""
from pathlib import Path
import sys,csv,json,collections
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
except ImportError:
 sys.exit('Install plotting dependency: python3 -m pip install matplotlib')
if len(sys.argv)!=2:sys.exit('Usage: python3 plot_training.py /path/to/training/output')
folder=Path(sys.argv[1]).expanduser().resolve()
file=folder/'episodes.csv'
if not file.exists():sys.exit('episodes.csv not found')
with file.open() as f: rows=list(csv.DictReader(f))
if not rows:sys.exit('No completed episodes in episodes.csv')
groups=collections.defaultdict(list)
for row in rows: groups[int(row['episode'])].append(row)
xs=sorted(groups)
def avg(ep,key):
 vals=[float(r[key]) for r in groups[ep] if r.get(key,'')!='']
 return sum(vals)/len(vals) if vals else float('nan')
def save(name,title,ylabel,series):
 plt.figure(figsize=(10,5))
 for label,ys in series:plt.plot(xs,ys,label=label,linewidth=1.6)
 plt.title(title);plt.xlabel('Training episode');plt.ylabel(ylabel);plt.grid(alpha=.2);plt.legend();plt.tight_layout()
 plt.savefig(folder/name,dpi=160);plt.close()
save('01_reward.png','DDQN reward per episode','Mean reward', [('Reward',[avg(e,'mean_reward') for e in xs])])
save('02_training_loss.png','DDQN optimizer loss','Mean DDQN loss',[('Training loss',[avg(e,'mean_ddqn_loss') for e in xs])])
save('03_sbs_energy.png','SBS modeled energy per episode','Energy (J)',[('Total SBS energy',[sum(float(r['modeled_energy_j']) for r in groups[e]) for e in xs])])
save('04_sbs_loss.png','SBS packet loss (per-UE-area)','Mean dropped / arrivals',[('Mean SBS drop fraction',[avg(e,'packet_loss_fraction') for e in xs])])
save('05_actions.png','Selected SBS actions','Action fraction',[(label,[sum(int(r[key]) for r in groups[e])/max(1,sum(int(r[k]) for r in groups[e] for k in ['action_active','action_sm1','action_sm2','action_sm3'])) for e in xs]) for label,key in [('ACTIVE','action_active'),('SM1','action_sm1'),('SM2','action_sm2'),('SM3','action_sm3')]])
summary=folder/'summary.json'
if summary.exists():
 data=json.loads(summary.read_text());eps=data.get('episodes',[])
 by={int(e['episode']):e for e in eps if 'episode' in e}
 valid=[e for e in xs if e in by]
 if valid:
  def get(e,k):return float(by[e].get('simulation_totals',{}).get(k,0))
  plt.figure(figsize=(10,5))
  for key in ['generated','delivered','dropped','waiting']:
   plt.plot(valid,[get(e,key) for e in valid],label=key)
  plt.title('Total network packet accounting');plt.xlabel('Training episode');plt.ylabel('Packets');plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(folder/'06_network_packets.png',dpi=160);plt.close()
  if any(by[e].get('mbs') for e in valid):
   plt.figure(figsize=(10,5))
   for key in ['delivered','admitted','occupancy']:
    plt.plot(valid,[float(by[e].get('mbs',{}).get(key,0)) for e in valid],label='MBS '+key)
   plt.title('MBS packet delivery and queue occupancy');plt.xlabel('Training episode');plt.ylabel('Packets');plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(folder/'07_mbs.png',dpi=160);plt.close()
print('Plots saved to:',folder)
for f in sorted(folder.glob('*.png')):print(' -',f.name)
