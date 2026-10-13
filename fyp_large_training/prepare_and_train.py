#!/usr/bin/env python3
"""Run a multi-episode MBS experiment using the user's existing train-ddqn.py.
Creates a patched COPY, never overwrites the original trainer.
"""
from pathlib import Path
import argparse, subprocess, sys, datetime, shutil
p=argparse.ArgumentParser()
p.add_argument('--episodes',type=int,default=200)
p.add_argument('--steps',type=int,default=128)
p.add_argument('--load',type=float,default=0.7)
p.add_argument('--agents',type=int,default=7)
p.add_argument('--fedavg-interval',type=int,default=500)
p.add_argument('--max-wall-seconds',type=int,default=14400)
a=p.parse_args()
here=Path(__file__).resolve().parent
project=here.parent
source=project/'train-ddqn.py'
if not source.is_file(): sys.exit(f'Missing {source}; place this folder INSIDE scratch/fyp-gym-bridge')
text=source.read_text()
if "ap.add_argument('--mbs-offload'" not in text:
    anchor="ap.add_argument('--backend'"
    if anchor not in text: sys.exit('Unexpected trainer format: backend option not found; no files changed')
    text=text.replace(anchor,"ap.add_argument('--mbs-offload',action='store_true',help='Enable MBS NR fallback')\n    "+anchor,1)
    anchor="if args.transport=='gym': command.append"
    if anchor not in text: sys.exit('Unexpected trainer format: command append not found; no files changed')
    text=text.replace(anchor,"if args.backend=='nr' and args.mbs_offload: command.append('--mbsOffload=1')\n        "+anchor,1)
    # Add final snapshot to summary so actual MBS delivery/queue can be graphed
    anchor="simulation_totals=obs.get(\"totals\")"
    if anchor in text:
        text=text.replace(anchor,"simulation_totals=obs.get(\"totals\"),mbs=obs.get(\"mbs\",{}),sbs_metrics=obs.get(\"metrics\",[])",1)
patched=project/'train-ddqn-mbs-experiment.py'
patched.write_text(text)
stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
out=project/'overnight'/f'mbs-training-{stamp}'
cmd=[sys.executable,str(patched),'--backend','nr','--transport','pipe','--agents',str(a.agents),'--sbs','7','--ues-per-sbs','2','--episodes',str(a.episodes),'--steps',str(a.steps),'--load',str(a.load),'--seed','13','--fedavg-interval',str(a.fedavg_interval),'--max-wall-seconds',str(a.max_wall_seconds),'--epsilon-horizon',str(max(1,a.episodes*a.steps)),'--mbs-offload','--output',str(out)]
print('Experiment output:',out,flush=True)
print('Running:', ' '.join(cmd),flush=True)
rc=subprocess.call(cmd)
print('Training exit status:',rc,flush=True)
if (out/'episodes.csv').exists():
    plot=subprocess.call([sys.executable,str(here/'plot_training.py'),str(out)])
    print('Plot exit status:',plot,flush=True)
if rc: sys.exit(rc)
