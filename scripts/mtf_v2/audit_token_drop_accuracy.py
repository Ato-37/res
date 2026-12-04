#!/usr/bin/env python3
"""Independent post-GO audit for 2026-12-05 token-drop accuracy.
Does not print raw IDs, hostnames, or input paths. Refuses output overwrite.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

CONDS=('standard','block_video_keys','drop_video')
TASKS=(('AA','Action Antonym',134,('q2l_AA.jsonl','q2l_AA_resume20261204.jsonl')),
       ('ST','Scene Transition',86,('q2l_ST_resume20261204.jsonl',)))
SPLIT_SHA='d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finite(x):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x): raise ValueError('invalid numeric field')
def jsonl(p):
    b=Path(p).read_bytes()
    if not b or not b.endswith(b'\n'): raise ValueError('empty or truncated JSONL')
    ls=b.splitlines()
    if any(not x.strip() for x in ls): raise ValueError('blank JSONL line')
    a=[json.loads(x) for x in ls]
    if not a or set(a[0])!={'meta'} or any('meta' in r or 'failure' in r for r in a[1:]): raise ValueError('invalid JSONL structure')
    return a[0]['meta'],a[1:]
def quantile(x,q):
    y=sorted(x); h=(len(y)-1)*q; i=int(math.floor(h)); f=h-i
    return y[i]*(1-f)+y[min(i+1,len(y)-1)]*f
def boot(x, qs, reps=20000):
    x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(0); means=np.empty(reps,dtype=np.float64)
    for start in range(0,reps,500):
        n=min(500,reps-start); idx=rng.integers(0,len(x),size=(n,len(x))); means[start:start+n]=x[idx].mean(axis=1)
    return [float(v) for v in np.quantile(means,qs,method='linear')]
def mean_ci(x): return boot(x,[.025,.975])
def exact_mcnemar(gained,lost):
    n=gained+lost
    if not n:return 1.0
    probs=[math.comb(n,k)/(2**n) for k in range(n+1)]
    return min(1.0,sum(p for p in probs if p<=probs[gained]+1e-15))
def summarize(rows):
    s=[int(r['conditions']['standard']['answer_index']==r['gold_index']) for r in rows]
    d=[int(r['conditions']['drop_video']['answer_index']==r['gold_index']) for r in rows]
    dif=[a-b for a,b in zip(d,s)]; gain=sum(a==1 and b==0 for a,b in zip(d,s)); loss=sum(a==0 and b==1 for a,b in zip(d,s))
    return {'n':len(rows),'correct_standard':sum(s),'correct_drop':sum(d),'difference_drop_minus_standard':float(sum(dif)/len(dif)),
      'bootstrap90':boot(dif,[.05,.95]),'bootstrap95':boot(dif,[.025,.975]),'gained':gain,'lost':loss,
      'mcnemar_exact_p':exact_mcnemar(gain,loss),
      'same_answer_drop_vs_standard':int(sum(r['conditions']['drop_video']['answer_index']==r['conditions']['standard']['answer_index'] for r in rows))}
def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--new-dir',type=Path,required=True); ap.add_argument('--old-dir',type=Path,required=True); ap.add_argument('--split',type=Path,required=True); ap.add_argument('--summary',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
 if a.out.exists(): raise FileExistsError('output exists')
 if sha(a.split)!=SPLIT_SHA: raise ValueError('frozen split hash mismatch')
 tasks=json.loads(a.split.read_text())['tasks']; all_rows={}; provenance=[]; common_provenance=None
 for short,task,n,old_names in TASKS:
  cohort=tasks[task]['test']
  if len(cohort)!=n or len(set(cohort))!=n: raise ValueError('frozen cohort mismatch')
  old={}
  for fn in old_names:
   m,rs=jsonl(a.old_dir/fn)
   for r in rs:
    if r['video'] in old: raise ValueError('old duplicate')
    finite(r['base_margin']); old[r['video']]=r
  if set(old)!=set(cohort): raise ValueError('old cohort incomplete')
  new={}; files=sorted(a.new_dir.glob(f'drop_{short}_*.jsonl'))
  if not files: raise ValueError('missing cohort shards')
  for p in files:
   m,rs=jsonl(p)
   contract={'script':'flow_token_drop_accuracy','task':task,'part':'test','skip':0,'n':n,'conditions':list(CONDS),'first_pruned_layer_zero_based':20,'frames':8,'pooling':[8,12,12],'precision':'bf16 model / fp32 lm_head','cache':False,'seed':0,'split_sha256':SPLIT_SHA}
   for k,v in contract.items():
    if m.get(k)!=v: raise ValueError('metadata contract mismatch: '+k)
   for k in ('torch','transformers','gpu','model_config_sha256','model_index_sha256','model_utils_sha256','script_sha256'):
    if not m.get(k): raise ValueError('missing provenance')
   here={k:m[k] for k in ('torch','transformers','gpu','model_config_sha256','model_index_sha256','model_utils_sha256','script_sha256')}
   if common_provenance is None: common_provenance=here
   elif common_provenance!=here: raise ValueError('runtime/model provenance differs across shards')
   for r in rs:
    vid=r.get('video')
    if vid not in old or vid in new: raise ValueError('unknown/duplicate new video')
    if r.get('gold_index')!=old[vid].get('gold_index') or r.get('n_options')!=2: raise ValueError('gold/options mismatch')
    pos=cohort.index(vid)
    if r.get('order')!=list(CONDS[pos%3:]+CONDS[:pos%3]) or set(r.get('conditions',{}))!=set(CONDS): raise ValueError('condition order mismatch')
    if r.get('tokens_before',0)-r.get('tokens_after',0)!=1152: raise ValueError('token removal mismatch')
    for c in CONDS:
     z=r['conditions'][c]
     if set(z)!={'seconds','margin','answer_index','option_logits','peak_allocated_mib'}: raise ValueError('condition schema mismatch')
     for k in ('seconds','margin','peak_allocated_mib',): finite(z[k])
     if z['seconds']<=0 or z['peak_allocated_mib']<=0 or len(z['option_logits'])!=2: raise ValueError('invalid condition measurement')
     for q in z['option_logits']: finite(q)
     if (0 if z['option_logits'][0]>=z['option_logits'][1] else 1)!=z['answer_index']: raise ValueError('argmax mismatch')
     if abs((z['option_logits'][r['gold_index']]-z['option_logits'][1-r['gold_index']])-z['margin'])>1e-5: raise ValueError('margin/logits mismatch')
    new[vid]=r
   provenance.append({'name_sha256':hashlib.sha256(p.name.encode()).hexdigest(),'file_sha256':sha(p),'rows':len(rs)})
  if set(new)!=set(cohort): raise ValueError('new cohort incomplete')
  rows=[new[v] for v in sorted(new)]
  parity=max(abs(r['conditions']['standard']['margin']-old[r['video']]['base_margin']) for r in rows)
  if parity>.01: raise ValueError('standard margin parity exceeds .01 nat')
  all_rows[short]=(rows,parity)
 pooled=all_rows['AA'][0]+all_rows['ST'][0]
 sm=summarize(pooled); lo,hi=sm['bootstrap90']; sm['equivalent_within_margin']=bool(lo>-.05 and hi<.05)
 tasks_out={k:{**summarize(v[0]),'max_standard_parity_abs_error':v[1]} for k,v in all_rows.items()}
 for v in tasks_out.values():
  v.pop('mcnemar_exact_p',None); v['analysis_role']='descriptive_only'
 drop_block=[abs(r['conditions']['drop_video']['margin']-r['conditions']['block_video_keys']['margin']) for r in pooled]
 drop_block_answers=sum(r['conditions']['drop_video']['answer_index']!=r['conditions']['block_video_keys']['answer_index'] for r in pooled)
 option_diffs=[max(abs(x-y) for x,y in zip(r['conditions']['drop_video']['option_logits'],r['conditions']['block_video_keys']['option_logits'])) for r in pooled]
 shifts=np.array([abs(r['conditions']['drop_video']['margin']-r['conditions']['standard']['margin']) for r in pooled],dtype=np.float64)
 times=np.array([r['conditions']['drop_video']['seconds']-r['conditions']['standard']['seconds'] for r in pooled],dtype=np.float64)
 time_out={'mean_seconds':{'standard':float(np.mean([r['conditions']['standard']['seconds'] for r in pooled])), 'block_video_keys':float(np.mean([r['conditions']['block_video_keys']['seconds'] for r in pooled])), 'drop_video':float(np.mean([r['conditions']['drop_video']['seconds'] for r in pooled]))},
  'median_seconds':{'standard':float(np.median([r['conditions']['standard']['seconds'] for r in pooled])), 'block_video_keys':float(np.median([r['conditions']['block_video_keys']['seconds'] for r in pooled])), 'drop_video':float(np.median([r['conditions']['drop_video']['seconds'] for r in pooled]))},
  'drop_minus_standard_mean':float(times.mean()), 'drop_minus_standard_bootstrap95':mean_ci(times), 'median_paired_ratio_drop_over_standard':float(np.median([r['conditions']['drop_video']['seconds']/r['conditions']['standard']['seconds'] for r in pooled]))}
 calc={'schema':'independent_token_accuracy_audit_v1','n_total':len(pooled),'cohort_counts':{k:len(v[0]) for k,v in all_rows.items()},'task_descriptive':tasks_out,'pooled':sm,
  'drop_vs_block':{'answer_disagreements':drop_block_answers,'max_abs_margin_error_nat':max(drop_block),'n_margin_error_over_0_02':sum(x>.02 for x in drop_block),'max_option_logit_abs_difference_diagnostic':max(option_diffs),'n_option_logit_difference_over_0_02_diagnostic':sum(x>.02 for x in option_diffs)},
  'absolute_margin_shift_nat':{'mean':float(shifts.mean()),'median':float(np.median(shifts)),'p95':float(np.quantile(shifts,.95,method='linear')),'share_over_0_3':float((shifts>.3).mean())},
  'time_seconds':time_out,
  'provenance_consistent_across_shards':True,'inputs':{'split_sha256':sha(a.split),'shards':provenance},'analysis':{'bootstrap_reps':20000,'seed':0,'quantile':'linear','equivalence_rule':'strict 90% CI inside (-.05,+.05)'}}
 # Compare independently recomputed fields with published/main summary values; safe to print only field names.
 src=json.loads(a.summary.read_text()); mismatches=[]
 def cmp(x,y,tol=1e-10):
  if isinstance(x,(int,float)) and isinstance(y,(int,float)): return math.isclose(float(x),float(y),rel_tol=0,abs_tol=tol)
  return x==y
 def compare_obj(label, got, want):
  if isinstance(got,dict) and isinstance(want,dict):
   for key in sorted(set(got)|set(want)):
    if key not in got or key not in want: mismatches.append(label+'.'+key)
    else: compare_obj(label+'.'+key,got[key],want[key])
  elif isinstance(got,list) and isinstance(want,list):
   if len(got)!=len(want): mismatches.append(label+'.length')
   else:
    for i,(x,y) in enumerate(zip(got,want)): compare_obj(label+f'[{i}]',x,y)
  elif isinstance(got,(int,float)) and not isinstance(got,bool) and isinstance(want,(int,float)) and not isinstance(want,bool):
   if not math.isclose(float(got),float(want),rel_tol=0,abs_tol=1e-10): mismatches.append(label)
  elif got!=want: mismatches.append(label)
 compare_obj('pooled',sm,src.get('pooled',{}))
 for k in ('AA','ST'): compare_obj('tasks.'+k,tasks_out[k],src.get('tasks',{}).get(k,{}))
 compare_obj('time',time_out,src.get('time',{}))
 peak={c:float(max(r['conditions'][c]['peak_allocated_mib'] for r in pooled)) for c in CONDS}
 compare_obj('max_peak_allocated_mib',peak,src.get('max_peak_allocated_mib',{}))
 margin_expected={'mean':float(shifts.mean()),'median':float(np.median(shifts)),'p95':float(np.quantile(shifts,.95,method='linear')),'share_over_0.3':float((shifts>.3).mean())}
 compare_obj('abs_margin_shift_nat',margin_expected,src.get('abs_margin_shift_nat',{}))
 calc['summary_comparison']={'matches':not mismatches,'mismatched_field_names':mismatches}
 with a.out.open('x') as f: json.dump(calc,f,indent=2,sort_keys=True)
 # Emit counts and digest only; no estimates, IDs, paths, or host names.
 print(json.dumps({'audit_sha256':sha(a.out),'n_total':len(pooled),'cohort_counts':calc['cohort_counts'],'summary_matches':not mismatches,'mismatch_count':len(mismatches),'output_written':True}))
if __name__=='__main__': main()
