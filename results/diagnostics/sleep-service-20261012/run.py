from pathlib import Path
import subprocess,json,time,argparse
parser=argparse.ArgumentParser();parser.add_argument("--only");args=parser.parse_args()
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]
assert str(ROOT)=='/home/saman/ns-allinone-3.40/ns-3.40-codex'
BIN=ROOT/'build/scratch/fyp-gym-bridge/ns3.40-fyp-nr-train-optimized'
for label,mode,diagnostic in [('active-no-diagnostics',0,False),('active',0,True),('sm1',1,True),('sm2',2,True),('sm3',3,True),('sm3-queued-stack',3,True),('sm1-inflight',1,True)]:
 if args.only and label!=args.only:continue
 out=BASE/label;out.mkdir(exist_ok=False)
 actions=[0]*80
 sleep_start=10 if label=='sm1-inflight' else 20
 wake={1:sleep_start+1,2:sleep_start+2,3:sleep_start+15}.get(mode,20)
 if mode:
  for k in range(sleep_start,wake):actions[k]=mode
 if label=='sm3-queued-stack':
  for k in range(41,56):actions[k]=3
 text=''.join(f'{a}\n' for a in actions);(out/'actions.txt').write_text(text)
 cmd=[str(BIN),'--numSbs=1','--uesPerSbs=20','--steps=80','--seed=13','--load=1']
 if diagnostic:cmd.append(f'--diagnosticsPrefix={out}/nr')
 (out/'command.json').write_text(json.dumps({'command':cmd,'cwd':str(out),'mode':mode,'steps':80,'sleep_request_s':.5+sleep_start*.001 if mode else None,'wake_request_s':.5+wake*.001 if mode else None},indent=2)+'\n')
 start=time.monotonic()
 with (out/'simulator.log').open('w') as log,(out/'simulator.err').open('w') as err:
  result=subprocess.run(cmd,cwd=out,input=text,text=True,stdout=log,stderr=err,timeout=600)
 (out/'execution.json').write_text(json.dumps({'exit_code':result.returncode,'wall_seconds':time.monotonic()-start},indent=2)+'\n')
 assert result.returncode==0,(label,result.returncode)
 rows=[json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
 assert len(rows)==81 and rows[-1]['done']
 for k,a in enumerate(actions):assert rows[k]['mask'][a]==1,(label,k,a,rows[k]['mask'])
 print(label,rows[-1]['totals'],flush=True)
