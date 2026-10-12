"""Bounded training on live ns-3 observations (stdio protocol, no radio replay)."""
import argparse,csv,importlib.util,json,os,random,select,subprocess,time,signal,math,socket
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ddqn',HERE/'ddqn-agent.py')
ddqn=importlib.util.module_from_spec(spec); spec.loader.exec_module(ddqn)

def fedavg(agents,counts):
    total=sum(counts)
    if total<=0: raise ValueError('FedAvg needs positive sample count')
    states=[a.online_network.state_dict() for a in agents]
    avg={k:sum(s[k]*(n/total) for s,n in zip(states,counts)) for k in states[0]}
    before=[{k:v.clone() for k,v in s.items()} for s in states]
    for a in agents: a.online_network.load_state_dict(avg)
    return [sum((before[i][k]-avg[k]).abs().sum().item() for k in avg) for i in range(len(agents))]

def read_observation(proc,log,timeout):
    deadline=time.monotonic()+timeout
    if not hasattr(proc,'fyp_buffer'): proc.fyp_buffer=b''
    while time.monotonic()<deadline:
        if b'\n' in proc.fyp_buffer:
            raw,proc.fyp_buffer=proc.fyp_buffer.split(b'\n',1)
            line=raw.decode()+'\n'; log.write(line); log.flush()
            if line.startswith('@FYP '): return json.loads(line[5:])
            continue
        ready,_,_=select.select([proc.stdout],[],[],max(0,deadline-time.monotonic()))
        if not ready: break
        data=os.read(proc.stdout.fileno(),65536)
        if not data: raise RuntimeError(f'simulator exited {proc.poll()}')
        proc.fyp_buffer+=data
    raise TimeoutError('bounded simulator observation timeout')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',choices=['logical','nr'],default='nr')
    ap.add_argument('--transport',choices=['pipe','gym'],default='pipe')
    ap.add_argument('--port',type=int,default=5559)
    ap.add_argument('--agents',type=int,choices=[1,7],default=1)
    ap.add_argument('--sbs',type=int,choices=[1,7],default=7)
    ap.add_argument('--ues-per-sbs',type=int,default=2)
    ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--episodes',type=int,default=1)
    ap.add_argument('--seed',type=int,default=13)
    ap.add_argument('--load',type=float,default=1,help='Fixed smoke load; use 0 to draw U(.3,2) each episode per DOCX')
    ap.add_argument('--fedavg-interval',type=int,default=0)
    ap.add_argument('--output',type=Path,default=HERE/'overnight/training-demo')
    ap.add_argument('--timeout',type=float,default=120)
    ap.add_argument('--max-wall-seconds',type=float,default=1800)
    ap.add_argument('--epsilon-horizon',type=int,default=20000)
    ap.add_argument('--weights',type=float,nargs=5,default=[1,1,3,1,.2])
    args=ap.parse_args()
    if args.transport=='gym' and args.backend!='nr': ap.error('gym transport is implemented for NR backend')
    if args.steps<1 or args.episodes<1 or args.epsilon_horizon<1 or args.load<0: ap.error('invalid bounded training configuration')
    if args.transport=='gym':
        with socket.socket() as check_socket: check_socket.bind(('127.0.0.1',args.port))
    if args.agents>args.sbs: ap.error('agents cannot exceed SBSs')
    out=args.output.resolve()
    if not out.is_relative_to(HERE): ap.error('output must be inside FYP bridge')
    out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    agents=[ddqn.DDQNAgent() for _ in range(args.agents)]
    initial=[torch.cat([p.detach().flatten() for p in a.online_network.parameters()]).clone() for a in agents]
    cfg=vars(args).copy(); cfg['output']=str(out); cfg.update(traffic_reference_packets=15,ema_alpha=.1,throughput_reference_bps=96e6,max_delay_s=.05,queue_capacity_packets=50,interval_s=.001,transition_power_w=11.7,sinr_normalization='engineering clip((dB+10)/40,0,1); missing DOCX specification',mbs_free_capacity='unmeasured 1.0 for NR no-offload scenario',input_dim=7,output_dim=4,gamma=.95,batch_size=64,replay_capacity=10000,target_sync=200,hidden=[64,64],transport='ns3-gym' if args.transport=='gym' else 'live ns-3 stdio',torch_version=str(torch.__version__))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    fields=['episode','step','global_step','agent','action','reward','energy','throughput','loss_component','delay','switching','epsilon','loss','replay_size','optimizer_updates','sinr_db','sinr_samples','delivered_packets','arrivals','drops','waiting','power_w','queue_start','delivered_delay_sum_s','waiting_age_sum_s','transition_s','mode_changed','transition_duration_s']
    stepfile=(out/'steps.csv').open('w'); writer=csv.DictWriter(stepfile,fieldnames=fields); writer.writeheader()
    aggfile=(out/'fedavg.jsonl').open('w')
    global_step=0; summary=[]; started=time.monotonic(); proc=None; gymenv=None; error=None
    try:
      for ep in range(args.episodes):
        episode_load=float(np.random.uniform(.3,2)) if args.load==0 else args.load
        binary=ROOT/'build/scratch/fyp-gym-bridge'/f'ns3.40-fyp-{args.backend}-train-optimized'
        if not binary.exists():
            matches=list(binary.parent.glob(f'ns3.40-fyp-{args.backend}-train-*'))
            if len(matches)!=1: raise FileNotFoundError(binary)
            binary=matches[0]
        command=[str(binary),f'--numSbs={args.sbs}',f'--uesPerSbs={args.ues_per_sbs}',f'--steps={args.steps}',f'--seed={args.seed+ep}',f'--load={episode_load}']
        if args.transport=='gym': command.append(f'--openGymPort={args.port}')
        env=os.environ.copy(); env['LD_LIBRARY_PATH']=str(ROOT/'build/lib')
        with (out/f'simulator-{ep}.log').open('w') as log, (out/f'simulator-{ep}.stderr').open('w') as err:
          proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log if args.transport=='gym' else subprocess.PIPE,stderr=err,text=True,bufsize=1,cwd=out,env=env)
          if args.transport=='gym':
            from ns3gym import ns3env
            def alarm_handler(signum,frame): raise TimeoutError('ns3-gym timeout')
            signal.signal(signal.SIGALRM,alarm_handler);signal.alarm(math.ceil(args.timeout))
            gymenv=ns3env.Ns3Env(port=args.port,startSim=False,stepTime=.001)
            signal.alarm(0)
            def gym_snapshot(data,info):
                snap=json.loads(info)
                for key in ['state','mask','components']:
                    if not np.allclose(data[key],snap[key],atol=1e-6): raise ValueError(f'gym transport mismatch {key}')
                    snap[key]=list(data[key])
                log.write('@FYP '+json.dumps(snap)+'\n');log.flush()
                return snap
            data,_,_,info=gymenv.get_state();obs=gym_snapshot(data,info)
          else: obs=read_observation(proc,log,args.timeout)
          rewards=np.zeros(args.agents); losses=[]
          for step in range(args.steps):
            if time.monotonic()-started>args.max_wall_seconds: raise TimeoutError('training wall budget reached')
            states=np.asarray(obs['state']).reshape(args.sbs,7); masks=np.asarray(obs['mask']).reshape(args.sbs,4)
            if not np.isfinite(states).all() or np.any(states<0) or np.any(states>1): raise ValueError('state bounds')
            actions=[0]*args.sbs
            for i,a in enumerate(agents):
              a.epsilon=max(.05,1-.95*min(global_step,args.epsilon_horizon)/args.epsilon_horizon)
              actions[i]=a.select_action(states[i],masks[i])
            if gymenv:
              signal.alarm(math.ceil(args.timeout));data,_,done,info=gymenv.step(actions);signal.alarm(0)
              nxt=gym_snapshot(data,info)
              if bool(done)!=bool(nxt['done']): raise ValueError('gym terminal mismatch')
            else:
              proc.stdin.write(' '.join(map(str,actions))+'\n'); proc.stdin.flush()
              nxt=read_observation(proc,log,args.timeout)
            ns=np.asarray(nxt['state']).reshape(args.sbs,7); nm=np.asarray(nxt['mask']).reshape(args.sbs,4)
            terms=np.asarray(nxt['components']).reshape(args.sbs,5)
            if not np.isfinite(terms).all() or np.any(terms<0) or np.any(terms>1): raise ValueError('reward component bounds')
            global_step+=1
            for i,a in enumerate(agents):
              t=terms[i]; w=args.weights; reward=float(w[0]*t[0]+w[1]*t[1]-w[2]*t[2]-w[3]*t[3]-w[4]*t[4])
              a.store_transition(states[i],actions[i],reward,ns[i],bool(nxt['done']),masks[i],nm[i])
              loss=a.train_step(); rewards[i]+=reward
              if loss is not None: losses.append(loss)
              metrics=nxt['metrics'][i]
              writer.writerow(dict(episode=ep,step=step+1,global_step=global_step,agent=i,action=actions[i],reward=reward,energy=t[0],throughput=t[1],loss_component=t[2],delay=t[3],switching=t[4],epsilon=a.epsilon,loss='' if loss is None else loss,replay_size=len(a.replay_buffer),optimizer_updates=a.training_steps,**metrics))
            if args.fedavg_interval and global_step%args.fedavg_interval==0 and len(agents)>1:
              counts=[len(a.replay_buffer) for a in agents]; changes=fedavg(agents,counts)
              aggfile.write(json.dumps(dict(step=global_step,counts=counts,parameter_l1_changes=changes))+'\n'); aggfile.flush()
            if global_step%100==0:
              stepfile.flush();
              if global_step%1000==0:
                for i,a in enumerate(agents): torch.save(dict(online=a.online_network.state_dict(),target=a.target_network.state_dict(),optimizer=a.optimizer.state_dict(),updates=a.training_steps,seed=args.seed,config=cfg),out/f'agent-{i}-latest.pt')
              print(f'step={global_step} updates={[a.training_steps for a in agents]} reward={rewards.tolist()}',flush=True)
            obs=nxt
            if nxt['done']: break
          if gymenv: gymenv.close();gymenv=None
          proc.wait(timeout=30)
          if proc.returncode: raise RuntimeError(f'simulator exit {proc.returncode}')
          summary.append(dict(episode=ep,load=episode_load,steps=step+1,rewards=rewards.tolist(),mean_loss=float(np.mean(losses)) if losses else None,simulation_totals=obs.get("totals")))
    except BaseException as exc:
      error=repr(exc)
      raise
    finally:
      signal.alarm(0)
      if gymenv: gymenv.close()
      if proc and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
      evidence=[]
      for i,a in enumerate(agents):
        path=out/f'agent-{i}.pt'; delta=float((torch.cat([p.detach().flatten() for p in a.online_network.parameters()])-initial[i]).abs().sum())
        torch.save(dict(online=a.online_network.state_dict(),target=a.target_network.state_dict(),optimizer=a.optimizer.state_dict(),updates=a.training_steps,seed=args.seed,config=cfg),path)
        evidence.append(dict(agent=i,optimizer_updates=a.training_steps,replay_size=len(a.replay_buffer),replay_samples=a.training_steps*a.batch_size,parameter_l1_change=delta,checkpoint=str(path)))
      result=dict(status='PASS' if error is None and len(summary)==args.episodes and all(a.training_steps>0 for a in agents) else 'PARTIAL',error=error,backend=args.backend,global_steps=global_step,episodes=summary,agents=evidence,wall_seconds=time.monotonic()-started)
      (out/'summary.json').write_text(json.dumps(result,indent=2)); stepfile.close(); aggfile.close(); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
