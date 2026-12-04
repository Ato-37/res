#!/usr/bin/env python3
"""Frozen heldout primary-endpoint analysis for complete q2l/v2q x AA/ST cohorts.

Reads stored JSONL only; never opens model/video data. Keeps video IDs in memory for
joins/validation but never writes or prints them. Bootstrap defaults are the
pre-estimate implementation freeze: percentile 95%, 20,000 video resamples,
NumPy quantile(method='linear'), seed 0. Primary endpoint Y_i is the mean absolute
margin change over 10 matched-random restores minus absolute change for top10.
Positive values favor top10 being closer to its baseline margin.
"""
import argparse, hashlib, json, math, pathlib, sys
from collections import Counter
import numpy as np
from scipy import stats

CONTRASTS = [
    ('q2l-AA', 'q2l', 'Action Antonym', 'q2l_AA'),
    ('q2l-ST', 'q2l', 'Scene Transition', 'q2l_ST'),
    ('v2q-AA', 'v2q', 'Action Antonym', 'v2q_AA'),
    ('v2q-ST', 'v2q', 'Scene Transition', 'v2q_ST'),
]
TEST_NAMES = {
    'q2l-AA': ['q2l_AA.jsonl', 'q2l_AA_resume20261204.jsonl'],
    'q2l-ST': ['q2l_ST_resume20261204.jsonl'],
    'v2q-AA': ['v2q_AA_resume20261204.jsonl'],
    'v2q-ST': ['v2q_ST_resume20261204.jsonl'],
}
DEV_NAMES = {
    'q2l-AA':['q2l_AA.jsonl'],
    'q2l-ST':['q2l_ST_resume20261204.jsonl'],
    'v2q-AA':['v2q_AA_resume20261204.jsonl'],
    'v2q-ST':['v2q_ST_resume20261204.jsonl'],
}
BOOT_REPS = 20_000
BOOT_SEED = 0
FROZEN_SELECTION_SHA256 = {
    'q2l':'807be063b8fe26f387079d8e8e5b10cbe9609debf14d0383459673484b00f2c3',
    'v2q':'189dfaab59931e53a5341a149cb5a776e55c74f74ba669c4ffc8bd30022ec722',
}
FROZEN_SPLIT_SHA256 = 'd8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d'
REPO_HOME = pathlib.Path.home() / 'res_mtf_local'
DEFAULT_SPLIT = REPO_HOME / 'scripts/mtf_v2/tvbench_split_v1.json'
DEFAULT_SELECTION_DIR = pathlib.Path.home() / 'external/mtf_v2/outputs'


def read_jsonl(path):
    rows=[]; metas=[]
    for no, line in enumerate(path.read_text().splitlines(), 1):
        try: obj=json.loads(line)
        except Exception as e: raise ValueError(f'{path.name}:{no}: invalid JSON') from e
        if 'meta' in obj:
            metas.append(obj['meta'])
        elif 'video' in obj:
            rows.append(obj)
        else:
            raise ValueError(f'{path.name}:{no}: unknown record shape')
    if len(metas) != 1: raise ValueError(f'{path.name}: expected exactly one metadata row, found {len(metas)}')
    return metas[0], rows


def holm(pvals):
    """Holm step-down adjusted p-values, returned in original order."""
    if any(v is None for v in pvals):
        return [None] * len(pvals)
    p=np.asarray(pvals, dtype=float)
    if p.ndim != 1 or not len(p) or not np.all(np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('p-values must be a finite 1-D array in [0,1]')
    order=np.argsort(p, kind='stable'); out=np.empty_like(p); running=0.0; m=len(p)
    for rank, idx in enumerate(order):
        running=max(running, (m-rank)*p[idx]); out[idx]=min(1.0, running)
    return out.tolist()


def validate_selection_hash(path, expected):
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError('frozen selection SHA-256 mismatch')
    return actual


def validate_head_sets(top, lm_sets):
    top_pairs=[tuple(map(int,h)) for h in top]
    if len(top_pairs)!=10 or len(set(top_pairs))!=10:
        raise ValueError('top set must contain 10 unique heads')
    target_layers=Counter(layer for layer,_ in top_pairs)
    if len(lm_sets)!=10:
        raise ValueError('expected exactly 10 random sets')
    for group in lm_sets:
        pairs=[tuple(map(int,h)) for h in group]
        if len(pairs)!=10 or len(set(pairs))!=10:
            raise ValueError('each random set must contain 10 unique heads')
        if Counter(layer for layer,_ in pairs)!=target_layers:
            raise ValueError('random-set layer counts differ from frozen top set')


def validate_unique_ids(ids, label):
    if len(set(ids))!=len(ids):
        raise ValueError(f'{label}: duplicate videos across source files')


def validate_cohort(ids, expected, label):
    if expected is not None and set(ids)!=set(expected):
        raise ValueError(f'{label}: cohort mismatch (counts only: observed={len(set(ids))}, expected={len(expected)}, missing={len(set(expected)-set(ids))}, extra={len(set(ids)-set(expected))})')


def agreement_summary(base, post):
    base=np.asarray(base); post=np.asarray(post)
    agrees=(base>0)==(post>0)  # zero remains classified as not-gold
    nontie=(base!=0)&(post!=0)
    return {
        'agree':int(np.count_nonzero(agrees)), 'n':int(agrees.size),
        'definition':'(base_margin > 0) == (post_margin > 0); zero is classified as not-gold',
        'non_tie_only':{'agree':int(np.count_nonzero(agrees & nontie)),'n':int(np.count_nonzero(nontie))},
        'non_tie_only_note':'descriptive supplement; excludes a pair if either margin is exactly zero',
    }


def video_boot_ci(values, reps=BOOT_REPS, seed=BOOT_SEED):
    x=np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)): raise ValueError('bootstrap requires finite video-level values')
    if reps < 1: raise ValueError('bootstrap reps must be positive')
    rng=np.random.default_rng(seed)
    means=np.empty(reps, dtype=np.float64)
    # Bounded memory: process 500 resamples at a time.
    for start in range(0, reps, 500):
        n=min(500, reps-start)
        idx=rng.integers(0, len(x), size=(n,len(x)))
        means[start:start+n]=x[idx].mean(axis=1)
    lo, hi=np.quantile(means, [0.025,0.975], method='linear')
    return [float(lo),float(hi)]


def summarize(rows, reps=BOOT_REPS):
    n=len(rows)
    if not n: raise ValueError('empty cohort')
    lm_keys=[f'restore_lm{i}' for i in range(10)]
    required={'full','restore_top10',*lm_keys}
    for r in rows:
        if not required.issubset(r.get('d',{})): raise ValueError('missing frozen condition keys')
        if not all(math.isfinite(float(r['d'][k])) for k in required): raise ValueError('nonfinite d value')
        if not math.isfinite(float(r['base_margin'])): raise ValueError('nonfinite baseline margin')
        if int(r['n_options']) != 2 or not 0 <= int(r['gold_index']) < 2: raise ValueError('expected exactly two options and a valid gold index')
    base=np.asarray([float(r['base_margin']) for r in rows])
    top_d=np.asarray([float(r['d']['restore_top10']) for r in rows])
    random_d=np.asarray([[float(r['d'][k]) for k in lm_keys] for r in rows])
    full_d=np.asarray([float(r['d']['full']) for r in rows])
    endpoint=np.abs(random_d).mean(axis=1)-np.abs(top_d)
    t_sd=float(endpoint.std(ddof=1)) if n>1 else float('nan')
    t_reason=None
    if t_sd==0.0 and endpoint.mean()==0.0:
        t_stat=0.0; p=1.0; t_reason='zero variance and zero mean: paired t statistic defined as 0, p=1'
    elif t_sd==0.0:
        t_stat=None; p=None; t_reason='zero variance with nonzero mean: paired t statistic/p-value undefined'
    else:
        test=stats.ttest_1samp(endpoint,popmean=0,alternative='two-sided')
        t_stat=float(test.statistic); p=float(test.pvalue)
    top_margin=base+top_d; random_margin=base[:,None]+random_d; full_margin=base+full_d
    def n_gt(x): return int(np.count_nonzero(x>0))
    def n_tie(x): return int(np.count_nonzero(x==0))
    return {
        'n_videos':n,
        'endpoint':{
            'definition':'per video mean(abs(random restore d[10])) - abs(top10 restore d)',
            'positive_favors':'top10 restored margin closer to baseline than layer-matched random restore mean',
            'mean_nat':float(endpoint.mean()),
            'bootstrap_percentile_95_nat':video_boot_ci(endpoint,reps,BOOT_SEED),
            'paired_t_vs_zero_two_sided_statistic':t_stat,
            'paired_t_vs_zero_two_sided_df':n-1,
            'paired_t_vs_zero_two_sided_p_raw':p,
            'paired_t_undefined_reason':t_reason,
        },
        'signed_margins':{
            'mean_baseline_gold_vs_best_foil_nat':float(base.mean()),
            'mean_top10_margin_change_nat':float(top_d.mean()),
            'mean_random_margin_change_nat':float(random_d.mean()),
            'mean_top10_post_restore_gold_vs_best_foil_nat':float(top_margin.mean()),
            'mean_random_post_restore_gold_vs_best_foil_nat':float(random_margin.mean()),
            'mean_full_path_block_margin_change_nat':float(full_d.mean()),
            'mean_full_path_block_post_margin_nat':float(full_margin.mean()),
        },
        'correct_counts_gold_margin_positive':{
            'baseline':{'correct':n_gt(base),'n':n},
            'top10_restore':{'correct':n_gt(top_margin),'n':n},
            'random_restores_pooled':{'correct':n_gt(random_margin),'n':int(random_margin.size),'mean_correct_per_set':float(np.mean([n_gt(random_margin[:,j]) for j in range(10)]))},
            'full_path_block':{'correct':n_gt(full_margin),'n':n},
        },
        'baseline_margin_sign_agreement_descriptive':{
            'top10_restore':agreement_summary(base,top_margin),
            'random_restores_pooled':agreement_summary(np.repeat(base,10),random_margin.reshape(-1)),
            'full_path_block':agreement_summary(base,full_margin),
            'interpretation':'descriptive agreement on stored gold-vs-best-foil margin sign; exact option identity is unavailable. Ties retain the old boolean rule and are classified as not-gold; the non-tie-only agreement is a descriptive supplement.',
        },
        'ties_exact_zero_margin':{
            'baseline':{'ties':n_tie(base),'n':n},
            'top10_post_restore':{'ties':n_tie(top_margin),'n':n},
            'random_post_restore_pooled':{'ties':n_tie(random_margin),'n':int(random_margin.size)},
            'full_path_block_post_margin':{'ties':n_tie(full_margin),'n':n},
            'tie_exclusion_note':'ties are reported separately; non-tie-only agreement is descriptive and does not alter the primary endpoint',
        },
        'positive_control_whole_path_block_descriptive_only':{
            'mean_abs_margin_shift_nat':float(np.abs(full_d).mean()),
            'bootstrap_percentile_95_nat':video_boot_ci(np.abs(full_d),reps,BOOT_SEED),
            'pass_fail_rule':'none frozen; no pass/fail interpretation',
        },
    }


def load_condition(label, path, task, prefix, data_dir, expected_videos=None, selection_dir=None, source_names=None):
    pieces=[]; metas=[]; file_hashes=[]
    for name in (source_names or TEST_NAMES[label]):
        p=data_dir/name
        digest=hashlib.sha256(p.read_bytes()).hexdigest(); file_hashes.append({'name':name,'sha256':digest})
        meta, rows=read_jsonl(p); metas.append(meta); pieces.extend(rows)
    ids=[r['video'] for r in pieces]
    validate_unique_ids(ids,label)
    validate_cohort(ids,expected_videos,label)
    base=metas[0]
    for m in metas:
        if m.get('mode')!='knock' or m.get('readout')!='fp32_lm_head' or m.get('rand_seed')!=777: raise ValueError(f'{label}: metadata mismatch')
        if m.get('task')!=task or m.get('pair')!=f'{path}:Action Antonym': raise ValueError(f'{label}: path/task selection metadata mismatch')
        if m.get('split_sha256')!=FROZEN_SPLIT_SHA256: raise ValueError(f'{label}: metadata split SHA-256 mismatch')
        if m.get('top')!=base.get('top') or m.get('lm_sets')!=base.get('lm_sets'): raise ValueError(f'{label}: selection/random-set metadata differs across pieces')
        try: validate_head_sets(m.get('top',[]),m.get('lm_sets',[]))
        except ValueError as e: raise ValueError(f'{label}: invalid frozen head-set structure: {e}') from e
    if selection_dir is not None:
        selection_file=selection_dir/f'loo_select_AA_{path}_20261129.json'
        selhash=validate_selection_hash(selection_file,FROZEN_SELECTION_SHA256[path])
        selection=json.loads(selection_file.read_text()); (key,info),=selection.items()
        if key!=f'{path}:Action Antonym' or info['top']!=base['top']: raise ValueError(f'{label}: output top set does not match frozen selection')
    else: selhash=None
    return pieces, {'files':file_hashes,'n_unique':len(ids),'selection_sha256':selhash,'rand_seed':base['rand_seed'],'n_random_sets':len(base['lm_sets']),'top_n':len(base['top']),'split_sha256':base.get('split_sha256')}


def run(data_dir, out_dir, part='test', split_path=None, selection_dir=None, reps=BOOT_REPS):
    data_dir=pathlib.Path(data_dir); out_dir=pathlib.Path(out_dir)
    if out_dir.exists(): raise FileExistsError(f'output directory exists: {out_dir}')
    expected_by={}
    if part=='test':
        if split_path is None: raise ValueError('--split is required for test cohort validation')
        split_raw=pathlib.Path(split_path).read_bytes()
        split_hash=hashlib.sha256(split_raw).hexdigest()
        if split_hash!=FROZEN_SPLIT_SHA256: raise ValueError('frozen split SHA-256 mismatch')
        split=json.loads(split_raw)
        expected_by={'Action Antonym':split['tasks']['Action Antonym']['test'],'Scene Transition':split['tasks']['Scene Transition']['test']}
    elif part!='dev': raise ValueError('part must be test or dev')
    analysis={}; provenance={}
    for label,path,task,prefix in CONTRASTS:
        rows,prov=load_condition(label,path,task,prefix,data_dir,expected_by.get(task) if expected_by else None, pathlib.Path(selection_dir) if selection_dir else None, (TEST_NAMES if part=='test' else DEV_NAMES)[label])
        analysis[label]=summarize(rows,reps); provenance[label]=prov
    raw=[analysis[k]['endpoint']['paired_t_vs_zero_two_sided_p_raw'] for k, *_ in CONTRASTS]
    adjusted=holm(raw)
    for (label,*_), adj in zip(CONTRASTS,adjusted):
        analysis[label]['endpoint']['holm_adjusted_p_family4']=None if adj is None else float(adj)
        analysis[label]['endpoint']['holm_alpha_0_05_reject']=None if adj is None else bool(adj<0.05)
    report={
      'schema':'frozen_head_restore_primary_v1','part':part,
      'protocol_source':'2026-12-03 pre-outcome protocol.md and dated experiment log; identical analysis rule',
      'additional_analysis_time_freeze':{'bootstrap':'percentile 95%, 20000 video resamples, seed=0, NumPy linear quantiles','paired_t':'two-sided one-sample paired contrast vs zero','multiple_testing':'Holm step-down across all four contrasts, alpha=.05','baseline_agreement':'stored baseline and post-arm gold-vs-best-foil margin signs agree; descriptive, exact-zero ties separate','positive_control':'mean absolute full-path-block margin shift with video bootstrap CI; descriptive only, no pass/fail','TOST_or_equivalence':'not performed; provisional 0.3 nat threshold excluded'},
      'bootstrap_reps':reps,'bootstrap_seed':BOOT_SEED,'holm_family_order':[x[0] for x in CONTRASTS],
      'holm_family_status':'unavailable because at least one paired t p-value is undefined' if any(p is None for p in raw) else 'computed across four contrasts',
      'provenance':provenance,'results':analysis,
    }
    out_dir.mkdir(parents=True,exist_ok=False)
    target=out_dir/'summary.json'
    with target.open('x') as f: json.dump(report,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
    print(json.dumps({'status':'complete','part':part,'n_by_contrast':{k:v['n_videos'] for k,v in analysis.items()},'output':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},sort_keys=True))
    return report


def synthetic_checks():
    # Known per-video d construction: endpoint is random abs mean minus top abs.
    rows=[]
    for i in range(8):
        top=-0.1 if i%2==0 else 0.1
        # random absolute shifts are exactly .4, so endpoint is +.3 for every video
        rows.append({'video':str(i),'base_margin':1.0,'gold_index':0,'n_options':2,'d':{'restore_top10':top,'full':-1.0,**{f'restore_lm{j}':(-.4 if j%2==0 else .4) for j in range(10)}}})
    s=summarize(rows,reps=400)
    assert abs(s['endpoint']['mean_nat']-.3)<1e-12 and np.allclose(s['endpoint']['bootstrap_percentile_95_nat'],[.3,.3],atol=1e-12)
    assert s['endpoint']['paired_t_vs_zero_two_sided_p_raw'] is None
    assert 'undefined' in s['endpoint']['paired_t_undefined_reason']
    assert s['correct_counts_gold_margin_positive']['full_path_block']=={'correct':0,'n':8}
    assert s['ties_exact_zero_margin']['full_path_block_post_margin']=={'ties':8,'n':8}
    assert s['baseline_margin_sign_agreement_descriptive']['full_path_block']['agree']==0
    # Equivalence/zero case is exactly zero and cannot produce positive direction.
    for r in rows:
        r['d']['restore_top10']=.4
        for j in range(10): r['d'][f'restore_lm{j}']=(-.4 if j%2==0 else .4)
    z=summarize(rows,reps=400)
    assert abs(z['endpoint']['mean_nat'])<1e-12 and np.allclose(z['endpoint']['bootstrap_percentile_95_nat'],[0.0,0.0],atol=1e-12)
    assert z['endpoint']['paired_t_vs_zero_two_sided_p_raw']==1.0
    # Tie handling and descriptive sign agreement: exact zero is not correct, but is reported as a tie.
    for r in rows: r['base_margin']=0.0; r['d']['restore_top10']=0.0
    ties=summarize(rows,reps=100)
    assert ties['ties_exact_zero_margin']['baseline']['ties']==8
    assert ties['ties_exact_zero_margin']['top10_post_restore']['ties']==8
    assert ties['baseline_margin_sign_agreement_descriptive']['top10_restore']['agree']==8
    assert ties['baseline_margin_sign_agreement_descriptive']['top10_restore']['non_tie_only']=={'agree':0,'n':0}
    # baseline tie with either positive or negative post-margin preserves the old boolean rule;
    # zero is not-gold, while non-tie-only excludes the tied pair.
    assert agreement_summary([0.0],[0.2])['agree']==0
    assert agreement_summary([0.0],[-0.2])['agree']==1
    assert agreement_summary([0.0],[-0.2])['non_tie_only']=={'agree':0,'n':0}
    # Holm step-down monotonicity and known values.
    assert np.allclose(holm([.01,.04,.03,.002]),[.03,.06,.06,.008])
    # q2l-AA 35+99 joining is checked on opaque synthetic IDs; no ID output.
    a=[f'v{i}' for i in range(35)]; b=[f'v{i}' for i in range(35,134)]
    validate_unique_ids(a+b,'synthetic_join'); validate_cohort(a+b,set(a+b),'synthetic_join')
    try: validate_unique_ids(a+[a[-1]],'synthetic_duplicate')
    except ValueError: pass
    else: raise AssertionError('duplicate join was not rejected')
    try: validate_cohort(a+b[:-1],set(a+b),'synthetic_missing')
    except ValueError: pass
    else: raise AssertionError('missing cohort member was not rejected')
    # Fail closed on unexpected selection hash and layer mismatch.
    try: validate_selection_hash(pathlib.Path(__file__), '0'*64)
    except ValueError: pass
    else: raise AssertionError('bad selection hash was not rejected')
    valid_top=[[1,i] for i in range(10)]
    wrong_layer_sets=[[[2,i] for i in range(10)] for _ in range(10)]
    try: validate_head_sets(valid_top, wrong_layer_sets)
    except ValueError: pass
    else: raise AssertionError('bad layer/head structure was not rejected')
    duplicate_random=[valid_top.copy() for _ in range(10)]
    duplicate_random[0][-1]=duplicate_random[0][0]
    try: validate_head_sets(valid_top, duplicate_random)
    except ValueError: pass
    else: raise AssertionError('duplicate random head was not rejected')
    bad_options=[dict(rows[0],n_options=3)]
    try: summarize(bad_options,reps=10)
    except ValueError: pass
    else: raise AssertionError('non-binary option count was not rejected')
    # Strict JSON serialization: undefined constant nonzero t-test is represented as null.
    json.dumps(s,allow_nan=False)
    print('synthetic_checks=PASS positive_direction zero_constant_nonzero_t_null ties_positive_negative duplicate_join missing_cohort bad_hash bad_layer Holm strict_json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part',choices=['test','dev'],default='test')
    p.add_argument('--data-dir',required=False,default='/tmp/mtf-heldout-20261203')
    p.add_argument('--out-dir')
    p.add_argument('--split',default=str(DEFAULT_SPLIT))
    p.add_argument('--selection-dir',default=str(DEFAULT_SELECTION_DIR))
    p.add_argument('--synthetic-checks',action='store_true')
    a=p.parse_args()
    if a.synthetic_checks: synthetic_checks()
    if a.out_dir:
        run(a.data_dir,a.out_dir,a.part,a.split if a.part=='test' else None,a.selection_dir,BOOT_REPS)
    elif not a.synthetic_checks: p.error('provide --out-dir or --synthetic-checks')
if __name__=='__main__': main()
