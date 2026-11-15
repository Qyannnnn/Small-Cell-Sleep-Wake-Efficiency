"""Independently recalculate logged CP2 state and reward values; no simulation synthesis.

Usage: python3 verify-evidence.py RUN_FOLDER [RUN_FOLDER ...]
Each folder is a trainer output (summary.json, steps.csv, simulator-*.log) produced
with the CP2 state/reward implementation.
"""
import csv,json,sys
from pathlib import Path
clip=lambda x:max(0.,min(1.,x))
STATE_DIM=10
def verify(p):
 summary=json.loads((p/'summary.json').read_text())
 assert summary['global_steps']>0
 cfg=json.loads((p/'config.json').read_text())
 batch=1 if cfg.get('algo')=='qlearning' else cfg.get('batch_size',64)  # tabular Q-learning updates one transition
 for a in summary['agents']:
  assert a['optimizer_updates']>0 and a['parameter_l1_change']>0
  assert a['replay_samples']==a['optimizer_updates']*batch
 rows=list(csv.DictReader((p/'steps.csv').open()))
 w=json.loads((p/'config.json').read_text()).get('weights',[1,1,3,1,.2])

 # Reward check. cp2 mode (up to v20): reward = weighted sum of the logged 0-1 CP2 terms.
 # real mode (v21): each term in real units x (weight x 400 / full size), written out here independently of
 # real_reward.py: W saved = E x 22.7, Mbps = delivered packets x 1200 B / 1 ms (uncapped), % dropped = L x 100,
 # delay ms = D x 50, switches = C. The logged r_* parts must match and add up to the reward.
 mode=cfg.get('reward_mode','cp2')
 for r in rows:
  actual=float(r['reward'])
  if mode=='real':
   full=[22.7,cfg['r_ref_mbps'],100.,50.,1.]
   real=[float(r['energy'])*22.7,float(r['delivered_packets'])*1200*8/1e6/.001,float(r['loss_component'])*100,
         float(r['delay'])*50,float(r['switching'])]
   parts=[s*wi*400/f*x for s,wi,f,x in zip([1,1,-1,-1,-1],w,full,real)]
   logged=[float(r['r_'+k]) for k in ('energy','throughput','loss','delay','switching')]
   for a,b in zip(logged,parts):assert abs(a-b)<=1e-6*max(1,abs(b)),(p.name,r['episode'],r['step'],a,b)
   expected=sum(parts)
   assert abs(actual-expected)<=1e-6*max(1,abs(expected)),(p.name,r['episode'],r['step'],actual,expected)
  else:
   expected=w[0]*float(r['energy'])+w[1]*float(r['throughput'])-w[2]*float(r['loss_component'])-w[3]*float(r['delay'])-w[4]*float(r['switching'])
   assert abs(actual-expected)<1e-9
 # Entire protocol stream proves each selected action respected previous mask.
 for sim in sorted(p.glob('simulator-*.log')):
  obs=[json.loads(x[5:]) for x in sim.read_text().splitlines() if x.startswith('@FYP ')]
  episode=int(sim.stem.split('-')[-1]);episode_rows=[r for r in rows if int(r['episode'])==episode]
  assert len(obs)==1+len(episode_rows)//len(summary['agents'])
  for r in episode_rows:assert obs[int(r['step'])-1]['mask'][int(r['agent'])*4+int(r['action'])]==1
  for o in obs:
   assert len(o['state'])%STATE_DIM==0 and all(0<=x<=1 for x in o['state'])
   for i in range(len(o['state'])//STATE_DIM):assert sum(o['state'][STATE_DIM*i+3:STATE_DIM*i+7])==1
   if 'totals' in o:
    t=o['totals'];assert t['generated']==t['delivered']+t['dropped']+t['waiting']
  ema=[0.]*(len(obs[0]['state'])//STATE_DIM)
  rref=cfg.get('throughput_reference_mbps',75);tref=cfg.get('traffic_reference_packets',15)  # run's own references (v9: 75, 15)
  for o in obs[1:]:
   for i,m in enumerate(o['metrics']):
    ema[i]=.7*ema[i]+.3*m['arrivals']
    if 'switch_initiated' not in m:continue
    terms=o['components'][5*i:5*i+5]
    served,drops,waiting=m['delivered_packets'],m['drops'],m['waiting']
    expected=[clip((22.7-m['power_w'])/22.7),min(1,served*1200*8/(.001*1e6)/rref),drops/max(1,served+drops),
              min(1,(m['delivered_delay_sum_s']+m['waiting_age_sum_s'])/max(1,served+waiting)/.05),m['switch_initiated']]
    for a,b in zip(terms,expected):assert abs(a-b)<1e-8,(p.name,a,b)
    assert abs(o['state'][STATE_DIM*i]-min(1,ema[i]/tref))<1e-7
    assert abs(o['state'][STATE_DIM*i+1]-clip(m['sbs_buffer']/100))<1e-7
 events=[json.loads(l) for l in (p/'fedavg.jsonl').read_text().splitlines()] if (p/'fedavg.jsonl').exists() else []
 assert all(all(v>0 for v in e['parameter_l1_changes']) for e in events)
 print('PASS',p.name,'rows',len(rows),'optimizer updates',[a['optimizer_updates'] for a in summary['agents']],'FedAvg events',len(events))
if __name__=='__main__':
 if len(sys.argv)<2:sys.exit(__doc__)
 for f in sys.argv[1:]:verify(Path(f).resolve())
