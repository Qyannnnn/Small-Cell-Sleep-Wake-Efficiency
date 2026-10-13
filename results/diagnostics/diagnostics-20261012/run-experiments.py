from pathlib import Path
import subprocess,json,time
ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).resolve().parent
assert str(ROOT)=='/home/saman/ns-allinone-3.40/ns-3.40-codex'
binary=ROOT/'build/scratch/fyp-gym-bridge/ns3.40-fyp-nr-train-optimized'
for label,load in [('A-load1',1.0),('B-load0.1',0.1)]:
 out=BASE/label
 out.mkdir(exist_ok=True)
 cmd=[str(binary),'--numSbs=7','--uesPerSbs=20','--seed=13',f'--load={load}','--steps=200',f'--diagnosticsPrefix={out}/nr']
 (out/'command.json').write_text(json.dumps({'command':cmd,'actions':'200 rows of seven ACTIVE (0) actions','cwd':str(out)},indent=2)+'\n')
 start=time.monotonic()
 with (out/'simulator.log').open('w') as log,(out/'simulator.err').open('w') as err:
  result=subprocess.run(cmd,cwd=out,input=('0 0 0 0 0 0 0\n'*200),text=True,stdout=log,stderr=err,timeout=300)
 duration=time.monotonic()-start
 (out/'execution.json').write_text(json.dumps({'exit_code':result.returncode,'wall_seconds':duration},indent=2)+'\n')
 if result.returncode:raise RuntimeError(f'{label} failed')
 rows=[json.loads(l[5:]) for l in (out/'simulator.log').read_text().splitlines() if l.startswith('@FYP ')]
 assert len(rows)==201 and rows[-1]['done']
 assert all(tuple(r['state'][i*7+3:i*7+6])==(0,0,0) for r in rows for i in range(7))
 print(label,round(duration,2),rows[-1]['totals'],flush=True)
