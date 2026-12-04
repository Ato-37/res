"""Independent aggregate audit of the frozen order-swap follow-up (local raw inputs)."""
import argparse
import json, math, hashlib, pathlib, statistics
import numpy as np
from scipy import stats
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--outputs',type=pathlib.Path,required=True)
ap.add_argument('--split',type=pathlib.Path,required=True)
ap.add_argument('--out',type=pathlib.Path,required=True)
a=ap.parse_args()
BASE=a.outputs
SW=BASE/'order_swap_20261204'; OR=BASE/'heldout_20261203'
SPLIT=a.split
SUMMARY=json.loads((SW/'summary.json').read_text())
EXPECTED_SPLIT='d8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    metas=[]; rows=[]; malformed=[]
    for ln,line in enumerate(p.read_text().splitlines(),1):
        x=json.loads(line)
        if 'meta' in x: metas.append(x['meta'])
        elif 'video' in x: rows.append(x)
        else: malformed.append(ln)
    assert len(metas)==1,(p.name,'meta_count',len(metas))
    return metas[0],rows,malformed

def holm(p):
    order=sorted(range(len(p)),key=lambda i:p[i]); out=[0.]*len(p); running=0.
    for rank,i in enumerate(order): running=max(running,(len(p)-rank)*p[i]);out[i]=min(1.,running)
    return out

def boot(x):
    rng=np.random.default_rng(0); x=np.asarray(x,dtype=np.float64); means=np.empty(20000)
    for start in range(0,20000,500):
        k=min(500,20000-start); ix=rng.integers(0,len(x),size=(k,len(x)));means[start:start+k]=x[ix].mean(axis=1)
    return np.quantile(means,[.025,.975],method='linear').tolist()

def changed(r, cond):
    b=r['base_margin']; m=b+(0 if cond=='none' else r['d'][cond])
    return (m>0)!=(b>0)
def output_counts(rows):
    n=len(rows); keys=['restore_lm%d'%i for i in range(10)]
    correct={c:0 for c in ['baseline','full','top','random']}; second={c:0 for c in ['none','full','top']}
    pos={};
    for pos_i,name in [(0,'first'),(1,'second')]:
        rr=[r for r in rows if (r['gold_index'] if r['base_margin']>0 else 1-r['gold_index'])==pos_i]
        pos[name]={'n_baseline':len(rr)}
        for label,c in [('full','full'),('top','restore_top10')]:pos[name]['changed_'+('full_block' if label=='full' else 'top10_restore')]=sum(changed(r,c) for r in rr)
        pos[name]['changed_random_mean']=sum(np.mean([changed(r,k) for k in keys]) for r in rr)
    for r in rows:
        if r['base_margin']>0: correct['baseline']+=1
        for cond,label in [('full','full'),('restore_top10','top')]:
            if r['base_margin']+r['d'][cond]>0: correct[label]+=1
        for k in keys:
            m=r['base_margin']+r['d'][k]
            correct['random'] += int(m>0)
        for cond,label in [('none','none'),('full','full'),('restore_top10','top')]:
            m=r['base_margin']+(0 if cond=='none' else r['d'][cond])
            second[label] += (r['gold_index'] if m>0 else 1-r['gold_index'])==1
    return {'baseline_correct':correct['baseline'],'full_correct':correct['full'],'top_correct':correct['top'],'random_correct':correct['random'],'random_n':10*n,'position_groups':pos,'second_position_chosen':second}

split_hash=sha(SPLIT); assert split_hash==EXPECTED_SPLIT
split=json.loads(SPLIT.read_text())['tasks']
allres={}; file_hashes={}; issues=[]
for label,task,orig_names,prefix in [
 ('q2l-AA','Action Antonym',['q2l_AA.jsonl','q2l_AA_resume20261204.jsonl'],'q2l_AA_swap'),
 ('q2l-ST','Scene Transition',['q2l_ST_resume20261204.jsonl'],'q2l_ST_swap')]:
    orig=[]; swap=[]; metas_o=[]; metas_s=[]; src=[]; dup=[]; malformed=[]
    for name in orig_names:
        p=OR/name; m,rs,mal=load(p); metas_o.append(m);orig+=rs;src.append(p);malformed+= [(p.name,z) for z in mal]
    swap_paths=sorted(SW.glob(prefix+'*.jsonl'))
    for p in swap_paths:
        m,rs,mal=load(p);metas_s.append(m);swap+=rs;src.append(p);malformed+= [(p.name,z) for z in mal]
    for name,rows in [('original',orig),('swapped',swap)]:
        ids=[r['video'] for r in rows]
        if len(ids)!=len(set(ids)): issues.append(label+' duplicate '+name)
        if set(ids)!=set(split[task]['test']): issues.append(label+' split coverage '+name)
    for j,m in enumerate(metas_o+metas_s):
        expected_variant='oo' if j<len(metas_o) else 'so'
        if m.get('variant','oo')!=expected_variant: issues.append(label+' wrong variant '+str(j))
        if m.get('split_sha256')!=EXPECTED_SPLIT or m.get('rand_seed')!=777 or m.get('readout')!='fp32_lm_head' or m.get('task')!=task or m.get('pair')!='q2l:Action Antonym': issues.append(label+' metadata mismatch '+str(j))
        if j and (m.get('top')!= (metas_o+metas_s)[0].get('top') or m.get('lm_sets')!=(metas_o+metas_s)[0].get('lm_sets')): issues.append(label+' head metadata parity '+str(j))
        top=m.get('top',[]); lms=m.get('lm_sets',[])
        if len(top)!=10 or len(set(map(tuple,top)))!=10 or len(lms)!=10 or any(len(s)!=10 or len(set(map(tuple,s)))!=10 for s in lms):issues.append(label+' selection dimensions')
        tc={}
        for x in top:tc[x[0]]=tc.get(x[0],0)+1
        for s in lms:
            lc={}
            for x in s:lc[x[0]]=lc.get(x[0],0)+1
            if lc!=tc:issues.append(label+' random layer counts')
    assert set(r['video'] for r in orig)==set(r['video'] for r in swap)
    om={r['video']:r for r in orig}; sm={r['video']:r for r in swap}
    # All frozen numerical fields must exist and be finite. Gold identity must be position-swapped.
    for side,rows in [('orig',orig),('swap',swap)]:
        for r in rows:
            want={'full','restore_top10',*[f'restore_lm{i}' for i in range(10)]}
            if not want.issubset(set(r.get('d',{}))) or (side=='swap' and set(r.get('d',{}))!=want):issues.append(label+' condition-key mismatch '+side)
            vals=[r.get('base_margin')]+list(r.get('d',{}).values())
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in vals):issues.append(label+' nonfinite '+side)
            if r.get('n_options')!=2 or r.get('gold_index') not in (0,1):issues.append(label+' invalid options '+side)
    if any(om[v]['gold_index'] != 1-sm[v]['gold_index'] for v in om): issues.append(label+' gold index not swapped')
    # Endpoint from swapped rows and original rows, paired t vs zero, fixed bootstrap.
    lm=[f'restore_lm{i}' for i in range(10)]
    ys=np.array([np.mean([abs(sm[v]['d'][k]) for k in lm])-abs(sm[v]['d']['restore_top10']) for v in sorted(sm)])
    yo=np.array([np.mean([abs(om[v]['d'][k]) for k in lm])-abs(om[v]['d']['restore_top10']) for v in sorted(om)])
    test=stats.ttest_1samp(ys,0.,alternative='two-sided'); adj=None
    both=(ys+yo)/2
    cnt=output_counts(swap)
    # summary file provenance and compare requested primary fields
    sh={p.name:sha(p) for p in src}; file_hashes[label]=sh
    if sh != SUMMARY['inputs_sha256'][label]: issues.append(label+' summary input hashes mismatch')
    old=SUMMARY['results'][label]
    exact={
      'n_videos':len(ys),
      'mean':float(ys.mean()),'ci':boot(ys),'p':float(test.pvalue),'holm':None,
      'original_mean':float(yo.mean()),'both_mean':float(both.mean()),'both_ci':boot(both),
      'position_counts':cnt,
    }
    allres[label]=exact
    allres[label]['original_position_counts']=output_counts(orig)
    # file-level row counts and hash-safe coverage key
    file_rows={}
    for p in src:
        m,rs,_=load(p); file_rows[p.name]={'data_rows':len(rs),'sha256':sha(p)}
    # compare to stored summary, carefully not printing IDs
    checks={
     'n':len(ys)==old['n_videos'],
     'mean':math.isclose(float(ys.mean()),old['swapped_order']['mean_nat'],rel_tol=0,abs_tol=1e-12),
     'bootstrap':np.allclose(boot(ys),old['swapped_order']['bootstrap95'],rtol=0,atol=1e-12),
     'p':math.isclose(float(test.pvalue),old['swapped_order']['p_raw_two_sided'],rel_tol=1e-9,abs_tol=1e-300),
     'holm':True,
     'position/counts':all(cnt['position_groups'][k]['n_baseline']==old['by_baseline_position']['swapped'][k]['n_baseline'] and cnt['position_groups'][k]['changed_full_block']==old['by_baseline_position']['swapped'][k]['changed_full_block'] and cnt['position_groups'][k]['changed_top10_restore']==old['by_baseline_position']['swapped'][k]['changed_top10_restore'] and math.isclose(cnt['position_groups'][k]['changed_random_mean'],old['by_baseline_position']['swapped'][k]['changed_random_mean'],abs_tol=1e-12) for k in cnt['position_groups']) and cnt['baseline_correct']==old['swapped_order_detail']['correct_counts_gold_margin_positive']['baseline']['correct'] and cnt['full_correct']==old['swapped_order_detail']['correct_counts_gold_margin_positive']['full_path_block']['correct'] and cnt['top_correct']==old['swapped_order_detail']['correct_counts_gold_margin_positive']['top10_restore']['correct'] and cnt['random_correct']==old['swapped_order_detail']['correct_counts_gold_margin_positive']['random_restores_pooled']['correct'] and cnt['second_position_chosen']['none']==old['second_position_chosen']['swapped']['none'] and cnt['second_position_chosen']['full']==old['second_position_chosen']['swapped']['full'] and cnt['second_position_chosen']['top']==old['second_position_chosen']['swapped']['restore_top10'],
    }
    if not all(checks.values()):issues.append(label+' summary comparison mismatch '+str(checks))
    allres[label]['summary_match']=checks
    allres[label]['file_rows']=file_rows
    allres[label]['coverage_n']=len(set(r['video'] for r in swap))
    allres[label]['duplicates_n']=len(swap)-len(set(r['video'] for r in swap))
    allres[label]['finite_check']='pass' if not any('nonfinite' in s for s in issues if s.startswith(label)) else 'fail'
    allres[label]['swapped_gold_index_opposite']='pass' if all(om[v]['gold_index']==1-sm[v]['gold_index'] for v in om) else 'fail'
# Frozen selection hash
selection_path=BASE/'loo_select_AA_q2l_20261129.json'
selection_hash=sha(selection_path) if selection_path.exists() else None
pvals=[allres[k]['p'] for k in ('q2l-AA','q2l-ST')]
holms=holm(pvals)
for label,padj in zip(('q2l-AA','q2l-ST'),holms):
    allres[label]['holm']=padj
    old=SUMMARY['results'][label]
    allres[label]['summary_match']['holm']=math.isclose(padj,old['swapped_order']['p_holm2'],rel_tol=1e-9,abs_tol=1e-300)
    if not allres[label]['summary_match']['holm']:
        issues.append(label+' Holm mismatch')
out={'audit':'independent CPU recomputation of order-swap follow-up','split_sha256':split_hash,'selection_sha256':selection_hash,'results':allres,'issues':issues,'summary_hash':sha(SW/'summary.json'),'source_hashes':file_hashes,'constraints':'Aggregate counts and hashes only; no raw IDs or text.'}
outpath=a.out
with outpath.open('x') as fo:fo.write(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps({'issues':issues,'cohorts':{k:v['n_videos'] for k,v in allres.items()},'all_summary_fields_match':all(all(v['summary_match'].values()) for v in allres.values())}))
