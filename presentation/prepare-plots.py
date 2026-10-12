"""Reproduce presentation plots and verify the documented example from saved data."""
from pathlib import Path
import os,json,csv,re,hashlib,math
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=HERE.parent
RUN=ROOT/'outputs/supervisor-nr-single-20261012'
rows=[json.loads(x) for x in (RUN/'transitions.jsonl').read_text().splitlines()]
raw=(RUN/'simulator-0.log').read_text().splitlines()
obs=[(i+1,json.loads(s[5:])) for i,s in enumerate(raw) if s.startswith('@FYP ')]
timeline=list(csv.DictReader((RUN/'nr-episode-0-timeline.csv').open()))
config=json.loads((RUN/'config.json').read_text())
for r in rows:
 before=obs[r['step']-1][1];after=obs[r['step']][1]
 assert r['state']==before['state'][:7] and r['next_state']==after['state'][:7]
 assert list(r['components'].values())==after['components'][:5]
 assert r['metrics']==after['metrics'][0]
 a=next(x for x in timeline if x['event']=='interval_model' and x['sbs']=='0' and abs(float(x['time_s'])-(.5+(r['step']-1)*.001))<1e-9)
 assert int(a['action'])==r['action']
 t=list(r['components'].values());w=config['weights']
 assert math.isclose(r['reward'],w[0]*t[0]+w[1]*t[1]-w[2]*t[2]-w[3]*t[3]-w[4]*t[4],abs_tol=1e-12)
doc=(ROOT/'SUPERVISOR_DEMO.md').read_text()
example=json.loads(re.search(r'```json\n(.*?)\n```',doc,re.S).group(1))
actual=next(r for r in rows if r['step']==example['step'] and r['agent']==example['agent'])
assert example==actual
with (RUN/'steps.csv').open() as f:csvrows=list(csv.DictReader(f))
c=next(r for r in csvrows if int(r['step'])==example['step'] and int(r['agent'])==0)
assert float(c['loss'])==example['training_loss'] and int(c['optimizer_updates'])==example['optimizer_updates']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
plots=HERE/'plots';plots.mkdir(exist_ok=True)
def save(fig,name):
 fig.savefig(plots/(name+'.png'),bbox_inches='tight');fig.savefig(plots/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
trained=[r for r in rows if r['training_loss'] is not None]
fig,ax=plt.subplots(figsize=(9,4))
ax.plot([r['optimizer_updates'] for r in trained],[r['training_loss'] for r in trained],color='#2563eb',linewidth=1.5)
ax.set(xlabel='Optimizer update',ylabel='Minibatch MSE loss',title='DDQN loss: 65 updates from one 128-step NR smoke run')
ax.grid(alpha=.2);fig.text(.12,-.02,'1 SBS / 4 UEs · seed 13 · load 0.1 · preliminary evidence; convergence unvalidated',fontsize=9)
save(fig,'ddqn-training-loss')
fig,ax=plt.subplots(figsize=(10,3.6))
ax.step([r['step'] for r in rows],[r['action'] for r in rows],where='mid',color='#7c3aed',linewidth=1.3)
ax.set_yticks([0,1,2,3],['ACTIVE','SM1','SM2','SM3']);ax.set(xlabel='Simulation decision step (1 ms each)',ylabel='Selected action',title='DDQN selected commands: one SBS, 128 decisions',xlim=(.5,128.5))
ax.grid(alpha=.2);fig.text(.12,-.02,'Commands, not instantaneous physical mode · transition/dwell masks apply · NR sleep suppression FAIL',fontsize=9)
save(fig,'sbs-selected-actions')
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
colors=['#16a34a','#2563eb','#dc2626','#d97706','#7c3aed']
for key,color in zip(['energy','throughput','loss','delay','switching'],colors):
 axes[0].plot([r['step'] for r in rows],[r['components'][key] for r in rows],label=key,color=color,linewidth=1.2)
axes[0].set(ylabel='Component value [0, 1]',title='Five recorded reward components and weighted total')
axes[0].legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.01),fontsize=8)
axes[1].plot([r['step'] for r in rows],[r['reward'] for r in rows],color='#111827',linewidth=1.4)
axes[1].set(xlabel='Simulation decision step (1 ms each)',ylabel='Total reward')
for ax in axes:ax.grid(alpha=.2)
fig.text(.12,-.01,'R = energy + throughput − 3 loss − delay − 0.2 switching · modeled rewards; valid sleep policy not established',fontsize=9)
fig.tight_layout();save(fig,'reward-components-and-total')
with (HERE/'plot-data.csv').open('w') as f:
 fields=['step','action','optimizer_update','training_loss','energy','throughput','loss','delay','switching','total_reward'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
 for r in rows:writer.writerow(dict(step=r['step'],action=r['action'],optimizer_update=r['optimizer_updates'],training_loss=r['training_loss'] if r['training_loss'] is not None else '',**r['components'],total_reward=r['reward']))
source_names=['transitions.jsonl','simulator-0.log','steps.csv','config.json','nr-episode-0-timeline.csv']
result=dict(status='PASS',run=str(RUN),verified_transitions=len(rows),optimizer_updates=len(trained),example_step=85,example_matches_document=True,previous_observation_log_line=obs[84][0],next_observation_log_line=obs[85][0],action_source='nr-episode-0-timeline.csv interval_model at 0.584 s',optimizer_source='steps.csv step=85 agent=0',reward_weights=config['weights'],sha256={n:hashlib.sha256((RUN/n).read_bytes()).hexdigest() for n in source_names})
(HERE/'example-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
