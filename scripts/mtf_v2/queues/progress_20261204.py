import json,datetime,os
from pathlib import Path
h=Path('/tmp/mtf-heldout-20261203')
counts={}
for arm,task,n in [('q2l','AA',134),('q2l','ST',86),('v2q','AA',134),('v2q','ST',86)]:
 seen=set()
 for f in ([h/f'{arm}_{task}_resume20261204.jsonl']+([h/'q2l_AA.jsonl'] if (arm,task)==('q2l','AA') else [])):
  if not f.exists():continue
  for line in f.read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if 'video' in r:seen.add(r['video'])
 counts[f'{arm}_{task}']={'complete':len(seen),'total':n}
remaining=sum(x['total']-x['complete'] for x in counts.values())
report={'time_jst':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),'cohorts':counts,'remaining':remaining,'eta_hours_at_40sec_per_video':round(remaining*40/3600,2),'token_drop_queued':True}
Path('/tmp/mtf-token-drop-20261204/progress_latest.json').write_text(json.dumps(report,indent=2))
with Path('/tmp/mtf-token-drop-20261204/progress_history.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
print(json.dumps(report,ensure_ascii=False))
