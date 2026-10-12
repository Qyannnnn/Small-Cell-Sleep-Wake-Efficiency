"""Independently recalculate logged mathematical results; no simulation synthesis."""
import csv,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
clip=lambda x:max(0.,min(1.,x))
def verify(folder):
 p=HERE/'overnight'/folder
 summary=json.loads((p/'summary.json').read_text())
 assert summary['global_steps']>0
 for a in summary['agents']:
  assert a['optimizer_updates']>0 and a['parameter_l1_change']>0
  assert a['replay_samples']==a['optimizer_updates']*64
 rows=list(csv.DictReader((p/'steps.csv').open()))
 for r in rows:
  actual=float(r['reward']);expected=float(r['energy'])+float(r['throughput'])-3*float(r['loss_component'])-float(r['delay'])-.2*float(r['switching'])
  assert abs(actual-expected)<1e-9
 # Entire protocol stream proves each selected action respected previous mask.
 for sim in sorted(p.glob('simulator-*.log')):
  obs=[json.loads(x[5:]) for x in sim.read_text().splitlines() if x.startswith('@FYP ')]
  episode=int(sim.stem.split('-')[-1]);episode_rows=[r for r in rows if int(r['episode'])==episode]
  assert len(obs)==1+len(episode_rows)//len(summary['agents'])
  for r in episode_rows:assert obs[int(r['step'])-1]['mask'][int(r['agent'])*4+int(r['action'])]==1
  for o in obs:
   assert len(o['state'])%7==0 and all(0<=x<=1 for x in o['state'])
   if 'totals' in o:
    t=o['totals'];assert t['generated']==t['delivered']+t['dropped']+t['waiting']
  ema=[0.]*(len(obs[0]['state'])//7)
  for o in obs[1:]:
   for i,m in enumerate(o['metrics']):
    ema[i]=.9*ema[i]+.1*m['arrivals']
    if 'queue_start' not in m:continue
    terms=o['components'][5*i:5*i+5]
    count=m['delivered_packets']+m['waiting']
    expected=[clip((22.7-m['power_w'])/21.6),clip(m['delivered_packets']*1200*8/.001/96e6),clip(m['drops']/max(1,m['queue_start']+m['arrivals'])),clip((m['delivered_delay_sum_s']+m['waiting_age_sum_s'])/(.05*count)) if count else 0,clip(m['transition_duration_s']/.005) if m['mode_changed'] else 0]
    for a,b in zip(terms,expected):assert abs(a-b)<1e-8,(folder,a,b)
    assert abs(o['state'][7*i]-clip(ema[i]/15))<1e-7
    assert abs(o['state'][7*i+1]-clip(m['waiting']/50))<1e-7
 print('PASS',folder,'rows',len(rows),'optimizer updates',[a['optimizer_updates'] for a in summary['agents']])
if __name__=='__main__':
 for f in ['logical-single-seed13','nr-single-smoke-seed13','nr-single-140ues-seed13','nr-seven-smoke-seed13','logical-fedavg-validation-seed13','nr-final-validation-seed13']:verify(f)
 events=[json.loads(l) for l in (HERE/'overnight/logical-fedavg-validation-seed13/fedavg.jsonl').read_text().splitlines()]
 assert len(events)==2 and all(all(v>0 for v in e['parameter_l1_changes']) for e in events)
 print('PASS two executed FedAvg events with nonzero parameter changes')
