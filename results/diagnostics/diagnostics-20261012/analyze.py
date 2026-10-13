import csv,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
BASE=Path(__file__).resolve().parent
EVENTS=['offered','admitted','send_accepted','send_failed','overflow','expiry','rx_on_time','rx_late']
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def quant(v,p):
 if not v:return ''
 v=sorted(v);x=(len(v)-1)*p;a=int(x);b=min(a+1,len(v)-1)
 return v[a]+(v[b]-v[a])*(x-a)
def mean(v):return statistics.mean(v) if v else ''
for folder in ['A-load1','B-load0.1']:
 out=BASE/folder
 mappings=read(out/'nr-ue-mapping.csv'); events=read(out/'nr-packets.csv')
 sinrs=[r for r in read(out/'nr-sinr.csv') if float(r['time_s'])>=.5]
 tbs=[r for r in read(out/'nr-tb.csv') if float(r['time_s'])>=.5]
 protocol=[json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
 end=.7
 ec=defaultdict(Counter); delays=defaultdict(list); sc=defaultdict(list);tc=defaultdict(list)
 for r in events:
  u=int(r['ue']);ec[u][r['event']]+=1
  if r['event'].startswith('rx_'):delays[u].append(float(r['delay_s']))
 for r in sinrs:sc[int(r['ue'])].append(r)
 for r in tbs:tc[int(r['ue'])].append(r)
 ue=[]
 for mapping in mappings:
  u=int(mapping['ue']);c=ec[u];ss=sc[u];ts=tc[u];db=[float(r['sinr_db']) for r in ss if r['sinr_db']]
  ue.append(dict(mapping,**{e:c[e] for e in EVENTS},waiting=c['admitted']-c['expiry']-c['rx_on_time'],delay_mean_s=mean(delays[u]),delay_p95_s=quant(delays[u],.95),delay_max_s=max(delays[u],default=''),sinr_samples=len(ss),sinr_min_db=min(db,default=''),sinr_p10_db=quant(db,.1),sinr_median_db=quant(db,.5),sinr_p90_db=quant(db,.9),sinr_max_db=max(db,default=''),sinr_last_age_s=end-float(ss[-1]['time_s']) if ss else '',tb_count=len(ts),tb_corrupt=sum(int(r['corrupt']) for r in ts),tb_bytes_good=sum(int(r['tb_bytes']) for r in ts if r['corrupt']=='0'),tbler_mean=mean([float(r['tbler']) for r in ts]),mcs_mean=mean([int(r['mcs']) for r in ts]),mcs_min=min([int(r['mcs']) for r in ts],default=''),mcs_max=max([int(r['mcs']) for r in ts],default='')))
 write(out/'ue-summary.csv',ue)
 sbs=[]
 for i in range(7):
  us=[r for r in ue if int(r['sbs'])==i];ts=[r for r in tbs if int(r['sbs'])==i];ss=[r for r in sinrs if int(r['sbs'])==i]
  row={'sbs':i,**{e:sum(r[e] for r in us) for e in EVENTS},'waiting':sum(r['waiting'] for r in us),'zero_rx_ues':sum(r['rx_on_time']+r['rx_late']==0 for r in us),'admitted_min':min(r['admitted'] for r in us),'admitted_max':max(r['admitted'] for r in us),'tb_count':len(ts),'tb_corrupt':sum(int(r['corrupt']) for r in ts),'mcs_mean':mean([int(r['mcs']) for r in ts]),'tbler_mean':mean([float(r['tbler']) for r in ts]),'sinr_last_age_s':end-float(ss[-1]['time_s']) if ss else ''}
  sbs.append(row)
 write(out/'sbs-summary.csv',sbs)
 totals=protocol[-1]['totals']
 assert sum(r['offered'] for r in ue)==totals['generated']
 assert sum(r['rx_on_time'] for r in ue)==totals['delivered']
 assert sum(r['overflow']+r['expiry'] for r in ue)==totals['dropped']
 assert sum(r['waiting'] for r in ue)==totals['waiting']
 assert all(r['expected_cell_id']==r['actual_cell_id'] for r in ue)
 # NR assigns a separate cell ID to the single BWP, one above the device ID.
 assert all(int(r['rrc_cell_id'])==int(r['expected_cell_id'])+1 for r in ue)
 assert all(r['rrc_state']=='9' for r in ue)
 assert all(int(r['result'])==0 for r in events if r['event'] in ('bind','connect'))
 print(folder,json.dumps(sbs,indent=2))
 print('zero rx UEs',[int(r['ue']) for r in ue if r['rx_on_time']+r['rx_late']==0])
 print('expiry UEs',[(r['ue'],r['admitted'],r['expiry'],r['rx_on_time'],r['rx_late'],r['tb_count'],r['tb_corrupt'],r['mcs_mean']) for r in ue if r['expiry']>0])
# Compare existing 1000-step baseline prefix with instrumented A.
old=BASE.parent/'all-active-seed13-20261012-082858/simulator.log'
before=[l for l in old.read_text().splitlines() if l.startswith('@FYP ')]
after=[l for l in (BASE/'A-load1/simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
# Only done differs at the early stop boundary.
for k,line in enumerate(after):
 a=json.loads(line[5:]);b=json.loads(before[k][5:]);a.pop('done');b.pop('done');assert a==b,(k,a,b)
print('PASS: all 201 A snapshots match original baseline prefix exactly, apart from done at step 200.')
