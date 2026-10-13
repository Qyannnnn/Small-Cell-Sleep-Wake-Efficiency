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
for folder in ['mcs1-seed13-load1','mcs0-grant-control-20steps']:
 out=BASE/folder
 mappings=read(out/'nr-ue-mapping.csv'); events=read(out/'nr-packets.csv')
 sinrs=[r for r in read(out/'nr-sinr.csv') if float(r['time_s'])>=.5]
 tbs=[r for r in read(out/'nr-tb.csv') if float(r['time_s'])>=.5]
 protocol=[json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
 end=.5+json.loads((out/'command.json').read_text())['steps']*.001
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

old=BASE.parent/'diagnostics-20261012/A-load1'
new=BASE/'mcs1-seed13-load1'
control=BASE/'mcs0-grant-control-20steps'
before=[json.loads(l[5:]) for l in (old/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
ctrl=[json.loads(l[5:]) for l in (control/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
for k,r in enumerate(ctrl):
 a=dict(r);b=dict(before[k]);a.pop('done');b.pop('done');assert a==b,k
print('PASS: traced MCS-0 control matches all 21 original baseline prefix snapshots except final done.')
comparison=[]
for label,out in [('MCS0-200',old),('MCS1-200',new)]:
 us=read(out/'ue-summary.csv');ss=read(out/'sbs-summary.csv')
 total={'experiment':label,**{k:sum(int(r[k]) for r in us) for k in EVENTS+['waiting','tb_count','tb_corrupt']}}
 total['zero_rx_ues']=sum(int(r['rx_on_time'])+int(r['rx_late'])==0 for r in us)
 comparison.append(total)
 for r in ss:
  r['throughput_mbps']=int(r['rx_on_time'])*1200*8/.2/1e6
 write(out/'sbs-throughput.csv',ss) if out==new else None
 print('COMPARISON',total)
write(BASE/'comparison.csv',comparison)
for name in ['mcs1-seed13-load1','mcs0-grant-control-20steps']:
 out=BASE/name;g=read(out/'nr-grants.csv');mapping=read(out/'nr-ue-mapping.csv');ues=read(out/'ue-summary.csv')
 settings=read(out/'nr-scheduler.csv')
 assert len(settings)==8 and all(r['fixed_mcs_dl']=='0' and r['scheduler_type']=='ns3::NrMacSchedulerTdmaRR' for r in settings)
 c=Counter((r['mcs'],r['rbg_units'],r['tb_bytes'],r['rejected']) for r in g)
 print(name,'GRANT PATTERNS',c.most_common(20))
 summaries=[]
 for m in mapping:
  rs=[r for r in g if r['sbs']==m['sbs'] and r['rnti']==m['rnti']]
  rx=ues[int(m['ue'])]
  summaries.append(dict(m,grant_candidates=len(rs),rejected=sum(r['rejected']=='1' for r in rs),rejected_8byte=sum(r['rejected']=='1' and r['tb_bytes']=='8' and r['mcs']=='0' and r['rbg_units']=='53' for r in rs),rejected_zero_allocation=sum(r['rejected']=='1' and r['rbg_units']=='0' for r in rs),accepted=sum(r['rejected']=='0' for r in rs),rx_on_time=rx['rx_on_time'],rx_late=rx['rx_late'],tb_count=rx['tb_count']))
 write(out/'ue-grants-summary.csv',summaries)
 print(name,'GRANTS total',len(g),'rejected',sum(r['rejected']=='1' for r in g),'8byte',sum(r['rejected']=='1' and r['tb_bytes']=='8' for r in g),'zero-allocation',sum(r['rejected']=='1' and r['rbg_units']=='0' for r in g),'UEs with8byte',sum(r['rejected_8byte']>0 for r in summaries))

# Exclude the wall-timeout attempt from results; check reproducibility of its prefix.
partial=[json.loads(l[5:]) for l in (BASE/'mcs1-incomplete-wall-timeout/simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
full=[json.loads(l[5:]) for l in (new/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
assert full[:len(partial)]==partial
print('PASS: completed MCS-1 run reproduces all',len(partial),'snapshots of the incomplete attempt exactly.')
old_ue=read(old/'ue-summary.csv');new_ue=read(new/'ue-summary.csv');ctrl_grants=read(control/'ue-grants-summary.csv')
stalled=[int(r['ue']) for r in old_ue if int(r['tb_count'])==0]
print('Previously no-TB UEs:',len(stalled),'with direct MCS-0 8-byte rejects:',sum(int(ctrl_grants[u]['rejected_8byte'])>0 for u in stalled),'with MCS1 TB:',sum(int(new_ue[u]['tb_count'])>0 for u in stalled))
for label,out in [('MCS0-200',old),('MCS1-200',new)]:
 ss=[r for r in read(out/'nr-sinr.csv') if float(r['time_s'])>=.5 and r['sinr_db']]
 ts=[r for r in read(out/'nr-tb.csv') if float(r['time_s'])>=.5]
 db=[float(r['sinr_db']) for r in ss]
 print(label,'SINR samples',len(db),'sample-weighted min/p10/median/p90/max',min(db),quant(db,.1),quant(db,.5),quant(db,.9),max(db),'MCS range',min(int(r['mcs']) for r in ts),max(int(r['mcs']) for r in ts))
 first={}
 for r in ts:first.setdefault(r['ue'],r)
 print(label,'first TB mcs distribution',Counter(r['mcs'] for r in first.values()),'last first TB ms',max(float(r['time_s'])-.5 for r in first.values())*1000)
