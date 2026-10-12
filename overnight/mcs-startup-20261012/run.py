from pathlib import Path
import json,subprocess,time
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]
assert str(ROOT)=='/home/saman/ns-allinone-3.40/ns-3.40-codex'
binary=ROOT/'build/scratch/fyp-gym-bridge/ns3.40-fyp-nr-train-optimized'
# The 20-step MCS-0 control directly observes the rejected-grant condition.
for name,steps,control in [('mcs1-seed13-load1',200,False),('mcs0-grant-control-20steps',20,True)]:
 out=BASE/name;out.mkdir(exist_ok=False)
 cmd=[str(binary),'--numSbs=7','--uesPerSbs=20','--seed=13','--load=1',f'--steps={steps}',f'--diagnosticsPrefix={out}/nr']
 if control:cmd.append('--diagnosticMcs0=1')
 actions='0 0 0 0 0 0 0\n'*steps
 (out/'actions.txt').write_text(actions)
 (out/'command.json').write_text(json.dumps({'command':cmd,'cwd':str(out),'steps':steps,'all_active':True},indent=2)+'\n')
 start=time.monotonic()
 with (out/'simulator.log').open('w') as log,(out/'simulator.err').open('w') as err:
  p=subprocess.run(cmd,cwd=out,input=actions,text=True,stdout=log,stderr=err,timeout=900)
 (out/'execution.json').write_text(json.dumps({'exit_code':p.returncode,'wall_seconds':time.monotonic()-start},indent=2)+'\n')
 assert p.returncode==0
 rows=[json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
 assert len(rows)==steps+1 and rows[-1]['done']
 assert all(tuple(r['state'][7*i+3:7*i+6])==(0,0,0) for r in rows for i in range(7))
 print(name,rows[-1]['totals'],flush=True)
