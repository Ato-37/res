"""Report local experiment status; this program does not deliver chat messages."""
import datetime
import json
import subprocess
from pathlib import Path

ROOT=Path('/tmp/mtf-token-drop-20261204')
HELD=Path('/tmp/mtf-heldout-20261203')

def rows(path):
    if not path.exists(): return []
    out=[]
    for line in path.read_text().splitlines():
        try: out.append(json.loads(line))
        except ValueError: continue  # a concurrently written final line may be partial
    return out

def service_state():
    try:
        p=subprocess.run(['systemctl','--user','show','mtf-followup-dec04.service','--property=ActiveState,SubState,Result,MainPID'],capture_output=True,text=True,timeout=5)
        if p.returncode: return {'ActiveState':'unknown'}
        return dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)
    except (OSError,subprocess.TimeoutExpired):
        return {'ActiveState':'unknown'}

def collect(root=ROOT,held=HELD,state=None):
    state=service_state() if state is None else state
    counts={}
    for arm,task,n in [('q2l','AA',134),('q2l','ST',86),('v2q','AA',134),('v2q','ST',86)]:
        paths=[held/f'{arm}_{task}_resume20261204.jsonl']
        if (arm,task)==('q2l','AA'): paths.append(held/'q2l_AA.jsonl')
        seen={r['video'] for path in paths for r in rows(path) if 'video' in r}
        counts[f'{arm}_{task}']={'complete':len(seen),'total':n}
    remaining=sum(max(0,x['total']-x['complete']) for x in counts.values())
    full=sum('video_number' in r and 'conditions' in r and 'failure' not in r for r in rows(root/'full.jsonl'))
    smoke=sum('video_number' in r and 'conditions' in r and 'failure' not in r for r in rows(root/'smoke.jsonl'))
    failed=state.get('ActiveState')=='failed'
    active=state.get('ActiveState') in ('active','activating')
    log=root/'full.log'
    gate=log.exists() and 'Block/drop parity exceeds prespecified tolerance' in log.read_text()[-8000:]
    token_status='failed' if failed else ('complete' if full==8 and state.get('ActiveState')=='inactive' and state.get('Result')=='success' else ('queued' if remaining and active else ('running' if active else 'unknown')))
    return {'time_jst':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
            'cohorts':counts,'remaining':remaining,'eta_hours_at_40sec_per_video':round(remaining*40/3600,2),
            'eta_scope':'heldout_only; token-drop ETA is unknown',
            'supervisor':state,'token_drop_queued':token_status=='queued',
            'token_drop':{'status':token_status,'smoke_complete':smoke,'full_complete':full,'full_total':8,
                          'gate_failure_recorded':gate,'eta_hours':None},
            'chat_delivery':'not_configured'}

def main():
    r=collect()
    (ROOT/'progress_latest.json').write_text(json.dumps(r,indent=2))
    with (ROOT/'progress_history.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')
    print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__': main()
