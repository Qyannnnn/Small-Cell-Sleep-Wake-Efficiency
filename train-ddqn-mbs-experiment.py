"""Bounded training on live ns-3 observations (stdio protocol, no radio replay)."""
import argparse,csv,importlib.util,json,os,random,select,subprocess,sys,time,signal,math,socket,hashlib
from pathlib import Path
import numpy as np
import torch
import real_reward
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

# ---- agent modules ----
# Registered in sys.modules under their own names so whole agent objects can be pickled
# into the resume checkpoint (resume.pt) and loaded again after a crash or restart.
spec=importlib.util.spec_from_file_location('ddqn',HERE/'ddqn-agent.py')
ddqn=importlib.util.module_from_spec(spec); sys.modules['ddqn']=ddqn; spec.loader.exec_module(ddqn)
spec=importlib.util.spec_from_file_location('rl_agents',HERE/'rl-agents.py')
rl=importlib.util.module_from_spec(spec); sys.modules['rl_agents']=rl; spec.loader.exec_module(rl)
DEFAULT_LR=dict(ddqn=ddqn.LEARNING_RATE,ppo=3e-4,qlearning=0.1)

def fedavg(agents,counts,scope='all'):
    """Sample-weighted FedAvg of the online networks. scope='hidden' keeps each agent's
    output layer local (personalised FedAvg) and averages only the hidden layers."""
    total=sum(counts)
    if total<=0: raise ValueError('FedAvg needs positive sample count')
    states=[a.online_network.state_dict() for a in agents]
    if hasattr(agents[0],'federated_average'): return agents[0].federated_average(agents,scope)
    keys=list(states[0])
    if scope=='hidden':  # output layer(s) stay local
        local=agents[0].local_keys() if hasattr(agents[0],'local_keys') else keys[-2:]
        keys=[k for k in keys if k not in local]
    avg={k:sum(s[k]*(n/total) for s,n in zip(states,counts)) for k in keys}
    before=[{k:v.clone() for k,v in s.items()} for s in states]
    for a in agents: a.online_network.load_state_dict(avg,strict=False)
    return [sum((before[i][k]-avg[k]).abs().sum().item() for k in avg) for i in range(len(agents))]

def agent_progress(agent):
    """Passive fingerprints used to detect resets between episodes."""
    def fingerprint(value):
        h=hashlib.sha256()
        def visit(x):
            if torch.is_tensor(x):
                h.update(str((tuple(x.shape),str(x.dtype))).encode());h.update(x.detach().cpu().numpy().tobytes())
            elif isinstance(x,np.ndarray):
                h.update(str((x.shape,str(x.dtype))).encode());h.update(x.tobytes())
            elif isinstance(x,dict):
                for key in sorted(x,key=str):visit(key);visit(x[key])
            elif isinstance(x,(list,tuple)):
                for item in x:visit(item)
            else:h.update(repr(x).encode())
        visit(value);return h.hexdigest()
    return dict(updates=agent.training_steps,replay_size=len(agent.replay_buffer),epsilon=agent.epsilon,
                online_sha256=fingerprint(agent.online_network.state_dict()),
                target_sha256=fingerprint(agent.target_network.state_dict()),
                optimizer_sha256=fingerprint(agent.optimizer.state_dict()),
                replay_sha256=fingerprint(list(agent.replay_buffer.buffer)))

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
    ap.add_argument('--mbs-offload',action='store_true',help='Enable MBS NR fallback')
    ap.add_argument('--backend',choices=['logical','nr'],default='nr')
    ap.add_argument('--transport',choices=['pipe','gym'],default='pipe')
    ap.add_argument('--port',type=int,default=5559)
    ap.add_argument('--agents',type=int,choices=[1,5,7],default=1)
    ap.add_argument('--sbs',type=int,choices=[1,5,7],default=7)
    ap.add_argument('--ues-per-sbs',type=int,default=2)
    ap.add_argument('--ues-min',type=int,default=0,help='Random layout (v10): min UEs per SBS (0 = fixed layout of --ues-per-sbs at 15 m)')
    ap.add_argument('--ues-max',type=int,default=0,help='Random layout: max UEs per SBS')
    ap.add_argument('--ue-dist-min',type=float,default=10,help='Random layout: min UE-SBS distance (m)')
    ap.add_argument('--ue-dist-max',type=float,default=70,help='Random layout: max UE-SBS distance (m)')
    ap.add_argument('--ue-traffic-ref',type=float,default=10,help='Random layout: UEs at which an SBS offers the reference load (more UEs, more traffic)')
    ap.add_argument('--indoor-share',type=float,default=0,help='Share of indoor (O2I) UE links with 3GPP building penetration loss (0 = all outdoor, as up to v9)')
    ap.add_argument('--o2i-low-loss-share',type=float,default=1,help='Share of indoor links with the low-loss building model')
    ap.add_argument('--antenna-side',type=int,default=4,help='v21: antenna array side of every gNB and UE (4 = 4x4, used up to v20; 1 = no beamforming gain)')
    ap.add_argument('--traffic-ref',type=float,default=15,help='CP2 traffic reference lambda_max, packets per step (v9 layout: 15)')
    ap.add_argument('--r-ref-mbps',type=float,default=75,help='CP2 throughput reference R_ref in Mbps, also the full-load point of the SBS power model (v9 layout: 75)')
    ap.add_argument('--sinr-min-db',type=float,default=40,help='CP2 SINR normalisation lower bound, dB (v9 layout: 40)')
    ap.add_argument('--sinr-max-db',type=float,default=80,help='CP2 SINR normalisation upper bound, dB (v9 layout: 80)')
    ap.add_argument('--scheduler',default='tdma-rr',choices=['tdma-rr','ofdma-rr','ofdma-pf'],help='NR MAC scheduler (v9: tdma-rr)')
    ap.add_argument('--sbs-bandwidth-mhz',type=float,default=20,help='SBS carrier bandwidth in MHz (v9-v11: 20; v12: 100)')
    ap.add_argument('--ue-dist-random',action='store_true',help='v14: v9 layout with each UE at U(--ue-dist-min, --ue-dist-max) m')
    ap.add_argument('--ue-nearest-home',action='store_true',help='Random distances: keep each UE nearer to its own SBS')
    ap.add_argument('--ue-positions',type=str,help='v19: fixed layout CSV (sbs, distance_m, x_m, y_m per UE), the same in every episode')
    ap.add_argument('--traffic-scale',type=float,default=1,help='Multiplier of every SBS offered traffic (v9: 1; v14: 0.5)')
    ap.add_argument('--mbs-tx-power-dbm',type=float,default=23,help='MBS transmit power in dBm (up to v12: 23; v13: 43)')
    ap.add_argument('--mbs-packets-per-step',type=int,default=10,help='MBS send budget per 1 ms step, shared by all SBS (up to v16: 10; v17: scaled to the traffic)')
    ap.add_argument('--mbs-capacity',type=int,default=100,help='MBS admitted outstanding packet limit (up to v16: 100)')
    ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--episodes',type=int,default=1)
    ap.add_argument('--seed',type=int,default=13)
    ap.add_argument('--load',type=float,default=1,help='Fixed smoke load; use 0 to draw U(.3,2) each episode per DOCX')
    ap.add_argument('--fedavg-interval',type=int,default=0)
    ap.add_argument('--fedavg-scope',choices=['all','hidden'],default='all',help='all = CP2 FedAvg of every layer; hidden = keep the output layer local')
    ap.add_argument('--nr-diagnostics',action='store_true',help='Write passive NR diagnostic CSV files for each episode')
    ap.add_argument('--output',type=Path,default=HERE/'overnight/training-demo')
    ap.add_argument('--timeout',type=float,default=120)
    ap.add_argument('--max-wall-seconds',type=float,default=1800)
    ap.add_argument('--epsilon-horizon',type=int,default=20000)
    ap.add_argument('--weights',type=float,nargs=5,default=[1,1,3,1,.2])
    ap.add_argument('--reward-mode',choices=['cp2','real'],default='cp2',help='v21: cp2 = 0-1 CP2 terms (up to v20); real = the same terms in real units x fixed multipliers (real_reward.py)')
    ap.add_argument('--learn-reward-scale',type=float,default=1.0,help='v21: agents learn from reward x this (real-unit reward / 400 = about the CP2 size the agents were tuned on); logs and results keep the real reward. Training only (accepted and ignored by evaluation and baseline scripts)')
    ap.add_argument('--explore-active-prob',type=float,default=0,help='Share of exploratory actions forced to ACTIVE when feasible (0 = plain epsilon-greedy)')
    ap.add_argument('--warmup-active-episodes',type=int,default=0,help='Initial episodes where every SBS stays ACTIVE; agents still store and learn; epsilon decay starts afterwards')
    # DDQN hyperparameters (CP2 Algorithm 3 grid); defaults are the ddqn-agent.py values.
    ap.add_argument('--algo',choices=['ddqn','ppo','qlearning'],default='ddqn',help='Agent inside the DF-DRL-ASM framework')
    ap.add_argument('--lr',type=float,default=None,help='Learning rate (default: DDQN 1e-3, PPO 3e-4, Q-learning alpha 0.1)')
    ap.add_argument('--ppo-rollout',type=int,default=512,help='PPO steps per agent between policy updates')
    ap.add_argument('--ppo-epochs',type=int,default=4)
    ap.add_argument('--ppo-entropy',type=float,default=0.01)
    # v21 PPO options (equal tuning care; defaults = the v20 PPO)
    ap.add_argument('--ppo-gae-lambda',type=float,default=0.95,help='v21: PPO GAE lambda')
    ap.add_argument('--ppo-clip',type=float,default=0.2,help='v21: PPO ratio clip (also the value clip range)')
    ap.add_argument('--ppo-value-coef',type=float,default=0.5,help='v21: PPO value-loss weight')
    ap.add_argument('--ppo-max-grad-norm',type=float,default=0.5,help='v21: PPO gradient-norm clip (actor and critic separately)')
    ap.add_argument('--ppo-lr-final',type=float,default=1.0,help='v21: PPO learning rate at the end of training as a fraction of --lr, linear anneal (1 = constant)')
    ap.add_argument('--ppo-target-kl',type=float,default=0.0,help='v21: PPO KL early stop target (0 = off)')
    ap.add_argument('--ppo-value-norm',action='store_true',help='v21: PPO critic learns returns scaled by their running mean / std')
    ap.add_argument('--ppo-value-clip',action='store_true',help='v21: PPO critic prediction moves at most --ppo-clip per update')
    ap.add_argument('--ddqn-loss',choices=['mse','huber'],default='mse',help='v21: DDQN TD loss (up to v20: mse)')
    ap.add_argument('--gamma',type=float,default=ddqn.GAMMA)
    ap.add_argument('--batch-size',type=int,default=ddqn.BATCH_SIZE)
    ap.add_argument('--target-sync',type=int,default=ddqn.TARGET_UPDATE_INTERVAL)
    ap.add_argument('--n-step',type=int,default=1,help='n-step returns for DDQN and (v20) Q-learning; 1 = plain one-step update (DDQN up to v17, Q-learning up to v19); the CP2 reward is unchanged')
    ap.add_argument('--q-watkins',action='store_true',help='v21 Q fix: Q-learning n-step window stops at the first non-greedy (exploratory) action (Watkins), so random sleeps do not poison the return')
    ap.add_argument('--q-alpha-power',type=float,default=0.0,help='v21q4 Q convergence: step of table entry (s,a) = max(alpha, 1/visits^w); 0 = fixed alpha (up to v21q2)')
    ap.add_argument('--q-init',type=float,default=0.0,help='v21q2 Q fix: starting value of every Q-table entry (about the expected return, reward/(1-gamma) in learning units); 0 = old zero start, under which the greedy policy never slept')
    ap.add_argument('--q-table',choices=['full','small'],default='full',help='v21q3: Q-table design (rl-agents.py TABLES): full = 5,400 states (up to v21q2), small = 576 states, the same 10 inputs grouped more coarsely; the Q-learning rule is unchanged')
    ap.add_argument('--fed-same-init',action='store_true',help='v20: every federated agent starts from the same model (agent 0), as in standard FedAvg')
    ap.add_argument('--replay-capacity',type=int,default=ddqn.REPLAY_CAPACITY)
    ap.add_argument('--hidden',type=int,nargs=2,default=[64,64])
    # v19: crash-safe training. --resume continues from <output>/resume.pt (full state, saved every --resume-every
    # episodes); --checkpoint-every keeps agent-<i>-ep<NNNN>.pt model checkpoints for choosing the tested model later.
    ap.add_argument('--resume',action='store_true',help='Continue from <output>/resume.pt if it exists (else start fresh in <output>)')
    ap.add_argument('--resume-every',type=int,default=10,help='Episodes between resume checkpoints (0 = none)')
    ap.add_argument('--checkpoint-every',type=int,default=0,help='Keep a model checkpoint every N episodes (0 = none)')
    args=ap.parse_args()
    if not 0<=args.explore_active_prob<=1 or args.warmup_active_episodes<0: ap.error('invalid exploration configuration')
    if args.lr is None: args.lr=DEFAULT_LR[args.algo]
    if args.algo=='ppo' and args.warmup_active_episodes: ap.error('PPO is on-policy: forced ACTIVE warm-up actions cannot be used (its initial policy is ACTIVE-biased instead)')
    if args.transport=='gym' and args.backend!='nr': ap.error('gym transport is implemented for NR backend')
    if args.steps<1 or args.episodes<1 or args.epsilon_horizon<1 or args.load<0: ap.error('invalid bounded training configuration')
    if args.transport=='gym':
        with socket.socket() as check_socket: check_socket.bind(('127.0.0.1',args.port))
    if args.agents>args.sbs: ap.error('agents cannot exceed SBSs')
    out=args.output.resolve()
    if not out.is_relative_to(HERE): ap.error('output must be inside FYP bridge')
    out.mkdir(parents=True,exist_ok=args.resume)
    resume_path=out/'resume.pt'
    resume=torch.load(resume_path,map_location='cpu',weights_only=False) if args.resume and resume_path.exists() else None
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(1)
    def make_agent():
        if args.algo=='ppo':
            return rl.PPOAgent(learning_rate=args.lr,gamma=args.gamma,batch_size=args.batch_size,rollout_length=args.ppo_rollout,
                               epochs=args.ppo_epochs,entropy_coef=args.ppo_entropy,hidden=tuple(args.hidden),initial_active_prob=args.explore_active_prob,
                               gae_lambda=args.ppo_gae_lambda,clip=args.ppo_clip,value_coef=args.ppo_value_coef,max_grad_norm=args.ppo_max_grad_norm,
                               lr_final_fraction=args.ppo_lr_final,anneal_updates=math.ceil(args.episodes*args.steps/args.ppo_rollout),
                               target_kl=args.ppo_target_kl,value_norm=args.ppo_value_norm,value_clip=args.ppo_value_clip)
        if args.algo=='qlearning':
            return rl.QLearningAgent(learning_rate=args.lr,gamma=args.gamma,explore_active_prob=args.explore_active_prob,n_step=args.n_step,watkins=args.q_watkins,
                                     q_init=args.q_init,table=args.q_table,alpha_power=args.q_alpha_power)
        return ddqn.DDQNAgent(learning_rate=args.lr,gamma=args.gamma,batch_size=args.batch_size,replay_capacity=args.replay_capacity,
                              target_update_interval=args.target_sync,hidden=tuple(args.hidden),explore_active_prob=args.explore_active_prob,n_step=args.n_step,
                              loss_type=args.ddqn_loss)
    agents=[make_agent() for _ in range(args.agents)]

    # ---- v20: federated agents start from the same model ----
    # Standard FedAvg starts every client from one global model. Up to v19 each agent had its own random start, so the
    # first FedAvg (step --fedavg-interval) averaged unrelated networks. With --fed-same-init every agent copies agent 0
    # (online and target network); independent runs (no FedAvg) are never changed. Agents are still created as before,
    # so the random-number streams (episode loads, traffic) stay the same as in v19.
    if args.fed_same_init and args.fedavg_interval and len(agents)>1:
        for a in agents[1:]:
            a.online_network.load_state_dict(agents[0].online_network.state_dict())
            if a.target_network is not a.online_network:
                a.target_network.load_state_dict(agents[0].target_network.state_dict())

    warmup_steps=args.warmup_active_episodes*args.steps
    # Linear epsilon decay (CP2 Algorithm 1), counted from the end of the ACTIVE warm-up.
    epsilon=lambda: max(.05,1-.95*min(max(0,global_step-warmup_steps),args.epsilon_horizon)/args.epsilon_horizon)
    initial=[torch.cat([p.detach().flatten() for p in a.online_network.parameters()]).clone() for a in agents]
    cfg=vars(args).copy(); cfg['output']=str(out); cfg.update(traffic_reference_packets=args.traffic_ref,ema_alpha=.3,throughput_reference_mbps=args.r_ref_mbps,max_delay_s=.05,queue_capacity_packets=100,interval_s=.001,transition_power_w=11.7,sinr_normalization=f'CP2: mean linear SINR over SBS UEs -> dB -> clip((dB-gamma_min)/(gamma_max-gamma_min)); gamma_min={args.sinr_min_db:g}, gamma_max={args.sinr_max_db:g} dB measured (CP2 gives none)',sinr_min_db=args.sinr_min_db,sinr_max_db=args.sinr_max_db,mbs_free_capacity='CP2: max(0,C_max-C_used)/C_max per interval; 0 without MBS offload',state_layout='traffic,buffer,sinr,one-hot ACTIVE/SM1/SM2/SM3,dwell,transition,mbs_free',reward_terms='CP2 Table 5: E=(P_active-P)/P_active with P_active=22.7W; R=min(1,Mbps/R_ref); L=drops/max(1,served+drops); D=min(1,mean delay/D_max); C=1 if a transition is initiated',input_dim=ddqn.STATE_DIM,output_dim=4,learning_rate=args.lr,batch_size=args.batch_size,replay_capacity=args.replay_capacity,target_sync=args.target_sync,transport='ns3-gym' if args.transport=='gym' else 'live ns-3 stdio',torch_version=str(torch.__version__),scheduler=args.scheduler)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    fields=['episode','step','global_step','agent','action','reward','energy','throughput','loss_component','delay','switching','epsilon','loss','replay_size','optimizer_updates','sinr_db','sinr_samples','delivered_packets','arrivals','drops','waiting','power_w','queue_start','delivered_delay_sum_s','waiting_age_sum_s','transition_s','sbs_buffer','switch_initiated','overflow','expiry','served_sinr_db','served_ues','r_energy','r_throughput','r_loss','r_delay','r_switching']
    episode_fields=['episode','seed','load','agent','steps','mean_reward','mean_ddqn_loss','epsilon_start','epsilon_end','modeled_energy_j','delivered_packets','throughput_mbps','dropped_packets','packet_loss_fraction','mean_delivered_delay_ms','action_active','action_sm1','action_sm2','action_sm3','optimizer_updates_start','optimizer_updates_end','replay_start','replay_end']
    LOGS={'steps':'steps.csv','fedavg':'fedavg.jsonl','transitions':'transitions.jsonl','episodes':'episodes.csv','persistence':'episode-persistence.jsonl'}

    # ---- start fresh, or resume after a crash / restart ----
    # Fresh: new log files with headers, episode 0.
    # Resume: agents, counters and random-number state come back from resume.pt, and every log file is cut back to
    # its length at that checkpoint, so the episodes after it are simply run again (at most --resume-every episodes).
    if resume is None:
        logs={k:(out/f).open('w') for k,f in LOGS.items()}
        start_ep=0
        global_step=0
        summary=[]
        previous_end=None
    else:
        agents=resume['agents']
        initial=resume['initial']
        start_ep=resume['next_episode']
        global_step=resume['global_step']
        summary=resume['summary']
        previous_end=resume['previous_end']
        random.setstate(resume['python_rng']); np.random.set_state(resume['numpy_rng']); torch.set_rng_state(resume['torch_rng'])
        logs={}
        for k,f in LOGS.items():
            fh=(out/f).open('r+')
            fh.truncate(resume['log_bytes'][k])
            fh.seek(0,os.SEEK_END)
            logs[k]=fh
        print(f'resumed from {resume_path}: episode {start_ep}, global step {global_step}',flush=True)

    stepfile=logs['steps']; writer=csv.DictWriter(stepfile,fieldnames=fields,extrasaction='ignore')
    aggfile=logs['fedavg']
    transitions=logs['transitions']
    episode_file=logs['episodes']; episode_writer=csv.DictWriter(episode_file,fieldnames=episode_fields,extrasaction='ignore')
    persistence_file=logs['persistence']
    if resume is None:
        writer.writeheader(); episode_writer.writeheader()

    # ---- checkpoint writers ----
    # save_resume: everything needed to continue exactly (whole agents incl. replay memory, RNG, log lengths); written
    # to a temporary file first, then renamed, so a crash while saving never leaves a broken resume.pt.
    # save_model: the same format as the final agent-<i>.pt (what evaluate-ddqn.py loads), kept for model selection.
    def save_resume(next_episode):
        for fh in logs.values(): fh.flush()
        state=dict(agents=agents,initial=initial,next_episode=next_episode,global_step=global_step,summary=summary,previous_end=previous_end,
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   log_bytes={k:fh.tell() for k,fh in logs.items()})
        torch.save(state,out/'resume.pt.tmp')
        os.replace(out/'resume.pt.tmp',resume_path)

    def save_model(episode):
        for i,a in enumerate(agents):
            torch.save(dict(online=a.online_network.state_dict(),target=a.target_network.state_dict(),optimizer=a.optimizer.state_dict(),
                            updates=a.training_steps,seed=args.seed,config=cfg,episode=episode,global_step=global_step),
                       out/f'agent-{i}-ep{episode:04d}.pt')

    started=time.monotonic(); proc=None; gymenv=None; error=None
    try:
      for ep in range(start_ep,args.episodes):
        progress_start=[agent_progress(a) for a in agents]
        if previous_end is not None and progress_start!=previous_end: raise RuntimeError('agent state reset between episodes')
        episode_load=float(np.random.uniform(.3,2)) if args.load==0 else args.load
        binary=ROOT/'build/scratch/fyp-gym-bridge'/f'ns3.40-fyp-{args.backend}-train-optimized'
        if not binary.exists():
            matches=list(binary.parent.glob(f'ns3.40-fyp-{args.backend}-train-*'))
            if len(matches)!=1: raise FileNotFoundError(binary)
            binary=matches[0]
        command=[str(binary),f'--numSbs={args.sbs}',f'--uesPerSbs={args.ues_per_sbs}',f'--steps={args.steps}',f'--seed={args.seed+ep}',f'--load={episode_load}']
        if args.ues_min: command += [f'--uesMin={args.ues_min}',f'--uesMax={args.ues_max}',f'--ueDistMin={args.ue_dist_min}',f'--ueDistMax={args.ue_dist_max}',f'--ueTrafficRef={args.ue_traffic_ref}']
        if args.ue_dist_random: command += ['--ueDistRandom=1',f'--ueDistMin={args.ue_dist_min}',f'--ueDistMax={args.ue_dist_max}']
        if args.ue_nearest_home: command.append('--ueNearestHome=1')

        # v19 fixed layout: the same UE positions every episode; traffic per SBS grows with its UE count.
        if args.ue_positions:
            command.append(f'--uePositions={Path(args.ue_positions).resolve()}')
            command.append(f'--ueTrafficRef={args.ue_traffic_ref}')
            command.append('--attachSeconds=1.0')

        if args.traffic_scale != 1: command.append(f'--trafficScale={args.traffic_scale:g}')
        if args.indoor_share: command += [f'--indoorShare={args.indoor_share}',f'--o2iLowLossShare={args.o2i_low_loss_share}']
        if args.antenna_side != 4: command.append(f'--antennaSide={args.antenna_side}')
        command += [f'--{k}={v}' for k, v, d in [('trafficRef',args.traffic_ref,15),('rRefMbps',args.r_ref_mbps,75),('sinrMinDb',args.sinr_min_db,40),('sinrMaxDb',args.sinr_max_db,80)] if v != d]
        if args.scheduler != 'tdma-rr': command.append(f'--scheduler={args.scheduler}')
        if args.sbs_bandwidth_mhz != 20: command.append(f'--sbsBandwidthMhz={args.sbs_bandwidth_mhz:g}')
        if args.mbs_tx_power_dbm != 23: command.append(f'--mbsTxPowerDbm={args.mbs_tx_power_dbm:g}')
        if args.mbs_packets_per_step != 10: command.append(f'--mbsPacketsPerStep={args.mbs_packets_per_step}')
        if args.mbs_capacity != 100: command.append(f'--mbsCapacity={args.mbs_capacity}')
        if args.ues_min: command.append('--attachSeconds=1.0')
        if args.backend=='nr' and args.mbs_offload: command.append('--mbsOffload=1')
        if args.transport=='gym': command.append(f'--openGymPort={args.port}')
        if args.nr_diagnostics and args.backend=='nr': command.append(f'--diagnosticsPrefix={out}/nr-episode-{ep}')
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
          agent_losses=[[] for _ in agents]; energy=np.zeros(args.agents); delivered=np.zeros(args.agents,dtype=int); drops=np.zeros(args.agents,dtype=int); arrivals=np.zeros(args.agents,dtype=int); delay_sum=np.zeros(args.agents); action_counts=np.zeros((args.agents,4),dtype=int)
          warmup=ep<args.warmup_active_episodes
          epsilon_start=[epsilon()]*args.agents
          for step in range(args.steps):
            if time.monotonic()-started>args.max_wall_seconds: raise TimeoutError('training wall budget reached')
            states=np.asarray(obs['state']).reshape(args.sbs,ddqn.STATE_DIM); masks=np.asarray(obs['mask']).reshape(args.sbs,4)
            if not np.isfinite(states).all() or np.any(states<0) or np.any(states>1): raise ValueError('state bounds')
            actions=[0]*args.sbs
            for i,a in enumerate(agents):
              if args.algo!='ppo': a.epsilon=epsilon()
              if warmup:
                if not masks[i][0]: raise ValueError('ACTIVE masked during warm-up')
                actions[i]=0
              else: actions[i]=a.select_action(states[i],masks[i])
            if gymenv:
              signal.alarm(math.ceil(args.timeout));data,_,done,info=gymenv.step(actions);signal.alarm(0)
              nxt=gym_snapshot(data,info)
              if bool(done)!=bool(nxt['done']): raise ValueError('gym terminal mismatch')
            else:
              proc.stdin.write(' '.join(map(str,actions))+'\n'); proc.stdin.flush()
              nxt=read_observation(proc,log,args.timeout)
            ns=np.asarray(nxt['state']).reshape(args.sbs,ddqn.STATE_DIM); nm=np.asarray(nxt['mask']).reshape(args.sbs,4)
            if not np.isfinite(ns).all() or np.any(ns<0) or np.any(ns>1): raise ValueError('next state bounds')
            totals=nxt['totals']
            if totals['generated']!=totals['delivered']+totals['dropped']+totals['waiting']: raise ValueError('packet accounting mismatch')
            terms=np.asarray(nxt['components']).reshape(args.sbs,5)
            if not np.isfinite(terms).all() or np.any(terms<0) or np.any(terms>1): raise ValueError('reward component bounds')
            global_step+=1
            for i,a in enumerate(agents):
              # Reward of SBS i (real_reward.py: cp2 = 0-1 CP2 terms, real = v21 real units); parts = signed points per term.
              t=terms[i]; parts=real_reward.reward_parts(args.reward_mode,t,nxt['metrics'][i],args.weights,args.r_ref_mbps)
              reward=float(sum(parts))
              # The agent learns from reward x --learn-reward-scale (v21); the logs keep the real reward.
              a.store_transition(states[i],actions[i],reward*args.learn_reward_scale,ns[i],bool(nxt['done']),masks[i],nm[i])
              loss=a.train_step(); rewards[i]+=reward
              if loss is not None:
                if not math.isfinite(loss): raise ValueError('non-finite training loss')
                losses.append(loss);agent_losses[i].append(loss)
              metrics=nxt['metrics'][i]
              energy[i]+=metrics['power_w']*.001;delivered[i]+=metrics['delivered_packets'];drops[i]+=metrics['drops'];arrivals[i]+=metrics['arrivals'];delay_sum[i]+=metrics['delivered_delay_sum_s'];action_counts[i,actions[i]]+=1
              transitions.write(json.dumps(dict(episode=ep,step=step+1,agent=i,state=states[i].tolist(),action=int(actions[i]),mask=masks[i].tolist(),components=dict(zip(['energy','throughput','loss','delay','switching'],map(float,t))),reward=reward,next_state=ns[i].tolist(),next_mask=nm[i].tolist(),done=bool(nxt['done']),metrics=metrics,modeled_energy_j=float(metrics['power_w'])*.001,training_loss=loss,optimizer_updates=a.training_steps))+'\n')
              writer.writerow(dict(episode=ep,step=step+1,global_step=global_step,agent=i,action=actions[i],reward=reward,energy=t[0],throughput=t[1],loss_component=t[2],delay=t[3],switching=t[4],epsilon=a.epsilon,loss='' if loss is None else loss,replay_size=len(a.replay_buffer),optimizer_updates=a.training_steps,**metrics,**{f'r_{n}':v for n,v in zip(real_reward.NAMES,parts)}))
            if args.fedavg_interval and global_step%args.fedavg_interval==0 and len(agents)>1:
              counts=[a.sample_count() if hasattr(a,'sample_count') else len(a.replay_buffer) for a in agents]; changes=fedavg(agents,counts,args.fedavg_scope)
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
          summary.append(dict(episode=ep,warmup=warmup,load=episode_load,steps=step+1,rewards=rewards.tolist(),mean_loss=float(np.mean(losses)) if losses else None,simulation_totals=obs.get("totals"),mbs=obs.get("mbs",{}),sbs_metrics=obs.get("metrics",[])))
          previous_end=[agent_progress(a) for a in agents]
          persistence_file.write(json.dumps(dict(episode=ep,start=progress_start,end=previous_end,previous_episode_persisted=ep>0))+'\n');persistence_file.flush()
          for i,a in enumerate(agents):
            episode_writer.writerow(dict(episode=ep,seed=args.seed+ep,load=episode_load,agent=i,steps=step+1,mean_reward=float(rewards[i]/(step+1)),mean_ddqn_loss=float(np.mean(agent_losses[i])) if agent_losses[i] else '',epsilon_start=epsilon_start[i],epsilon_end=a.epsilon,modeled_energy_j=float(energy[i]),delivered_packets=int(delivered[i]),throughput_mbps=float(delivered[i])*1200*8/((step+1)*.001)/1e6,dropped_packets=int(drops[i]),packet_loss_fraction=float(drops[i])/max(1,int(arrivals[i])),mean_delivered_delay_ms=float(delay_sum[i])/max(1,int(delivered[i]))*1000,action_active=int(action_counts[i,0]),action_sm1=int(action_counts[i,1]),action_sm2=int(action_counts[i,2]),action_sm3=int(action_counts[i,3]),optimizer_updates_start=progress_start[i]['updates'],optimizer_updates_end=a.training_steps,replay_start=progress_start[i]['replay_size'],replay_end=len(a.replay_buffer)))
          episode_file.flush();stepfile.flush();transitions.flush()

          # ---- end of episode: model checkpoint (kept) and resume checkpoint (overwritten) ----
          # Episode numbers count finished episodes: ep0050 = the model after 50 episodes.
          # No resume checkpoint after the last episode; the final agent-<i>.pt files cover that.
          if args.checkpoint_every and (ep+1)%args.checkpoint_every==0:
            save_model(ep+1)
          if args.resume_every and (ep+1)%args.resume_every==0 and ep+1<args.episodes:
            save_resume(ep+1)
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
        torch.save(dict(online=a.online_network.state_dict(),target=a.target_network.state_dict(),optimizer=a.optimizer.state_dict(),updates=a.training_steps,seed=args.seed,config=cfg,replay=list(a.replay_buffer.buffer),epsilon=a.epsilon,global_step=global_step,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state()),path)
        evidence.append(dict(agent=i,optimizer_updates=a.training_steps,replay_size=len(a.replay_buffer),replay_samples=a.training_steps*a.batch_size,parameter_l1_change=delta,checkpoint=str(path)))
      result=dict(status='PASS' if error is None and len(summary)==args.episodes and all(a.training_steps>0 for a in agents) else 'PARTIAL',error=error,backend=args.backend,global_steps=global_step,episodes=summary,agents=evidence,wall_seconds=time.monotonic()-started,resumed_from_episode=start_ep if resume else None)
      (out/'summary.json').write_text(json.dumps(result,indent=2)); stepfile.close(); aggfile.close(); transitions.close();episode_file.close();persistence_file.close(); print(json.dumps(result,indent=2))

      # A finished run no longer needs its resume checkpoint (large: it holds the replay memory).
      if result['status']=='PASS' and resume_path.exists():
        resume_path.unlink()
if __name__=='__main__': main()
