from pathlib import Path
import csv,json,statistics,collections,bisect
BASE=Path(__file__).resolve().parent
NAMES=['active','sm1','sm2','sm3','sm3-queued-stack','sm1-inflight']
def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def write(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def observations(out):return [json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
def within(t,lo,hi):return lo-1e-9<=t<hi-1e-9
assert observations(BASE/'active')==observations(BASE/'active-no-diagnostics')
print('PASS: all 81 all-active @FYP snapshots match with/without passive packet tags and traces.')
summary=[];phases=[]
for name in NAMES:
 out=BASE/name;rows=observations(out);ev=read(out/'nr-packets.csv');radio=read(out/'nr-radio.csv');tl=read(out/'nr-timeline.csv');tbs=read(out/'nr-tb.csv')
 settings=read(out/'nr-scheduler.csv')
 assert len(settings)==2 and all(r['starting_mcs_dl']=='1' and r['fixed_mcs_dl']=='0' and r['scheduler_type']=='ns3::NrMacSchedulerTdmaRR' for r in settings)
 actions=[int(a) for a in (out/'actions.txt').read_text().split()];mode=json.loads((out/'command.json').read_text())['mode']
 gates=[r for r in tl if r['event']=='availability'];windows=[(float(gates[k]['time_s']),float(gates[k+1]['time_s'])) for k in range(0,len(gates),2)]
 assert len(gates)%2==0 and all(gates[k]['available']=='0' and gates[k+1]['available']=='1' for k in range(0,len(gates),2))
 c=collections.Counter(r['event'] for r in ev);total=rows[-1]['totals'];delays=[float(r['delay_s']) for r in ev if r['event']=='rx_on_time']
 assert c['offered']==total['generated'] and c['rx_on_time']==total['delivered'] and c['overflow']+c['expiry']==total['dropped']
 assert total['generated']==total['delivered']+total['dropped']+total['waiting']
 admitted={r['packet_id']:r for r in ev if r['event']=='admitted'};send={r['packet_id']:float(r['time_s']) for r in ev if r['event']=='send_accepted'}
 data=[r for r in radio if r['event']=='data_frame'];tags=[r for r in radio if r['event']=='packet_fragment'];ctrl=[r for r in radio if r['event']=='control_frame']
 # Match the tagged PHY frame to the receiver's existing TB trace using UE and frame end time.
 frame={r['frame_id']:r for r in data};by_ue=collections.defaultdict(list)
 for r in tbs:by_ue[int(r['ue'])].append((float(r['time_s']),r))
 success_by_id=collections.defaultdict(list);all_by_id=collections.defaultdict(list);matched_good=set();unmatched=set()
 for r in tags:
  key=r['packet_id'];assert key in admitted
  all_by_id[key].append(r)
  end=float(r['time_s'])+float(r['duration_s']);ue=int(admitted[key]['ue']);ts=by_ue[ue]
  near=[tb for t,tb in ts if abs(t-end)<=1e-6]
  if not near:unmatched.add(r['frame_id'])
  elif any(tb['corrupt']=='0' for tb in near):
   success_by_id[key].append(r);matched_good.add(r['frame_id'])
 attribution=[]
 for r in ev:
  if r['event']!='rx_on_time':continue
  t=float(r['time_s']);key=r['packet_id'];window=next(((lo,hi) for lo,hi in windows if within(t,lo,hi)),None)
  if not window:continue
  lo,hi=window;good=[x for x in success_by_id[key] if float(x['time_s'])+float(x['duration_s'])<=t+1e-6]
  before=[x for x in good if float(x['time_s'])<lo-1e-9];during=[x for x in good if within(float(x['time_s']),lo,hi)]
  category='mixed_successful_frames' if before and during else 'new_successful_radio_frames_during_unavailable' if during else 'successful_radio_frames_before_sleep' if before else 'unmatched'
  attribution.append(dict(packet_id=key,ue=r['ue'],send_s=send.get(key,''),rx_s=t,delay_s=r['delay_s'],sleep_start_s=lo,wake_complete_s=hi,successful_frames_before_sleep=len(before),successful_frames_during_unavailable=len(during),category=category))
 if attribution:write(out/'reception-attribution.csv',attribution)
 off_frames=[r for r in data if r['available']=='0'];off_tags=[r for r in tags if r['available']=='0'];off_ctrl=[r for r in ctrl if r['available']=='0']
 assert all(r['frame_id'] in {x['frame_id'] for x in off_tags} for r in off_frames)
 assert all(r['tx_power_dbm']=='-20' for r in off_frames+off_tags+off_ctrl)
 send_off=[r for r in ev if r['event']=='send_accepted' and any(within(float(r['time_s']),lo,hi) for lo,hi in windows)]
 assert not send_off
 # Independently recalculate modeled power and energy reward from interval endpoints and receptions.
 energy=0
 for row in rows[1:]:
  m=row['metrics'][0];f=m['transition_s']/.001;physical_mode=round(row['state'][3]*3)
  steady=11.7+11*min(1,m['delivered_packets']*1200*8/.001/96e6) if physical_mode==0 else [22.7,7,1.95,1.1][physical_mode]
  expected=11.7*f+steady*(1-f)
  assert abs(expected-m['power_w'])<1e-8
  assert abs(row['components'][0]-max(0,min(1,(22.7-expected)/21.6)))<1e-8
  energy+=m['power_w']*.001
 row=dict(test=name,generated=c['offered'],admitted=c['admitted'],accepted_sends=c['send_accepted'],send_failures=c['send_failed'],on_time_rx=c['rx_on_time'],late_rx=c['rx_late'],overflow=c['overflow'],expiry=c['expiry'],waiting=total['waiting'],delay_mean_ms=statistics.mean(delays)*1000,delay_max_ms=max(delays)*1000,modeled_sbs_energy_j=energy,off_data_frames=len(off_frames),off_successful_tagged_frames=sum(r['frame_id'] in matched_good for r in off_frames),off_control_frames=len(off_ctrl),off_distinct_packet_ids=len({r['packet_id'] for r in off_tags}),rx_during_unavailable=len(attribution),pre_sleep_only_rx=sum(r['category']=='successful_radio_frames_before_sleep' for r in attribution),mixed_rx=sum(r['category']=='mixed_successful_frames' for r in attribution),off_only_rx=sum(r['category']=='new_successful_radio_frames_during_unavailable' for r in attribution),unmatched_tagged_frames=len(unmatched),accepted_sends_while_unavailable=len(send_off))
 summary.append(row);print(json.dumps(row))
 for cycle,(lo,hi) in enumerate(windows,1):
  start=round((lo-.5)/.001);wake_index=next(k for k in range(start+1,len(actions)) if actions[k]==0);wake=.5+wake_index*.001
  deact=[0,.0000355,.0005,.005][mode];dwell=[0,.000071,.001,.010][mode];wake_duration=deact
  assert abs(hi-(wake+wake_duration))<1e-9
  assert wake-(lo+deact)>=dwell-1e-9
  # Validate wake mask throughout actual deactivation/minimum dwell at decision instants.
  for k in range(start+1,wake_index):
   t=.5+k*.001
   if t<lo+deact+dwell-1e-9:assert rows[k]['mask'][0]==0
  assert rows[wake_index]['mask'][0]==1
  model=[r for r in tl if r['event']=='interval_model' and lo-1e-9<=float(r['time_s'])<wake-1e-9]
  wake_model=[r for r in tl if r['event']=='interval_model' and wake-1e-9<=float(r['time_s'])<hi-1e-9]
  assert abs(sum(float(r['transition_s']) for r in model)-deact)<1e-9
  assert abs(sum(float(r['transition_s']) for r in wake_model)-wake_duration)<1e-9
  for phase,a,b in [('deactivating',lo,lo+deact),('steady_sleep',lo+deact,wake),('waking',wake,hi)]:
   d=[r for r in data if within(float(r['time_s']),a,b)];ct=[r for r in ctrl if within(float(r['time_s']),a,b)]
   pr=dict(test=name,cycle=cycle,phase=phase,start_s=a,end_s=b,duration_ms=(b-a)*1000,data_frames=len(d),successful_tagged_frames=sum(r['frame_id'] in matched_good for r in d),control_frames=len(ct),timer_check='PASS',application_gate_check='PASS',new_nr_data_suppression_check='FAIL' if d else 'PASS_OBSERVED_NO_START',observed_dwell_ms=(wake-lo-deact)*1000,required_dwell_ms=dwell*1000)
   phases.append(pr);print('PHASE',json.dumps(pr))
write(BASE/'summary.csv',summary);write(BASE/'phases.csv',phases)
print('PASS: every timing, action-mask, application-gate, power-formula and packet-accounting assertion; PHY suppression failures explicitly recorded.')
