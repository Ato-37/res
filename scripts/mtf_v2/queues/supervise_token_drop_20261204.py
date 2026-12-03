import os,time,subprocess,json
from pathlib import Path
r=Path('/tmp/mtf-token-drop-20261204')
held=Path('/tmp/mtf-heldout-20261203')
repo=Path.home()/'res_mtf_local'
py=str(Path.home()/'external/mtf-venv/bin/python')
# Original shell did not persist, but its current GPU child remains alive.
while True:
 try:os.kill(935464,0)
 except ProcessLookupError:break
 time.sleep(10)
for arm,task,n in [('q2l','Action Antonym',86),('v2q','Action Antonym',134),('v2q','Scene Transition',86)]:
 # first remaining q2l cohort is Scene Transition
 if arm=='q2l':task='Scene Transition'
 short='AA' if task=='Action Antonym' else 'ST'
 out=held/f'{arm}_{short}_resume20261204.jsonl'
 if out.exists():
  count=sum('video' in json.loads(s) for s in out.read_text().splitlines())
  if count==n:continue
  raise RuntimeError(f'Partial existing output {out.name}: {count}')
 cmd=[py,str(held/'run.py'),'--mode','knock','--part','test','--task',task,'--skip_n','0','--n_per_task','0','--n_random','10','--select',str(Path.home()/f'external/mtf_v2/outputs/loo_select_AA_{arm}_20261129.json'),'--split',str(repo/'scripts/mtf_v2/tvbench_split_v1.json'),'--fp32_readout','--out',str(out)]
 with (held/f'{arm}_{short}_resume20261204.log').open('x') as f:
  subprocess.run(cmd,cwd=repo,stdout=f,stderr=subprocess.STDOUT,check=True)
subprocess.run(['python3',str(r/'check_predecessor.py')],check=True)
for count,reps,label in [(1,1,'smoke'),(8,3,'full')]:
 with (r/f'{label}.log').open('x') as f:
  subprocess.run([py,str(r/'run.py'),'--n',str(count),'--reps',str(reps),'--skip',str(107 if label=='smoke' else 108),'--out',str(r/f'{label}.jsonl')],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=repo)
