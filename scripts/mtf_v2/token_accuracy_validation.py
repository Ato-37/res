"""Check frozen whole-cohort token-drop artifacts before any endpoint aggregation."""
import hashlib
import json
import math
from pathlib import Path

SPLIT_SHA = 'd8a689bf2f7702387e6aba08493b2b5469b2c13322e8aa85a58bb2955d521c6d'
CONDITIONS = ['standard', 'block_video_keys', 'drop_video']
TASKS = [('AA', 'Action Antonym', ['q2l_AA.jsonl', 'q2l_AA_resume20261204.jsonl']),
         ('ST', 'Scene Transition', ['q2l_ST_resume20261204.jsonl'])]


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_strict(path):
    raw=path.read_bytes()
    if not raw or not raw.endswith(b'\n'):raise ValueError('Empty/truncated JSONL')
    if any(not line.strip() for line in raw.splitlines()):raise ValueError('Blank JSONL record')
    rows=[json.loads(line) for line in raw.splitlines()]
    if not rows or set(rows[0])!={'meta'}:raise ValueError('First row must be metadata')
    if any('meta' in r or 'failure' in r or 'video' not in r for r in rows[1:]):raise ValueError('Invalid/failure body row')
    return rows[0]['meta'],rows[1:]


def finite(v):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Nonfinite/nonnumeric measurement')


def validate_new_row(r, position, gold):
    expected={'video','gold_index','n_options','tokens_before','tokens_after','order','conditions'}
    if set(r)!=expected or type(r['gold_index']) is not int or r['gold_index'] not in (0,1) or r['n_options']!=2:raise ValueError('Two-choice row schema mismatch')
    if r['gold_index']!=gold:raise ValueError('Old/new gold index differs')
    if type(r['tokens_before']) is not int or type(r['tokens_after']) is not int or r['tokens_before']-r['tokens_after']!=1152 or r['tokens_after']<1:raise ValueError('Invalid retained token counts')
    offset=position%3
    if r['order']!=CONDITIONS[offset:]+CONDITIONS[:offset] or set(r['conditions'])!=set(CONDITIONS):raise ValueError('Condition order/set differs from frozen design')
    for c in CONDITIONS:
        v=r['conditions'][c]
        if set(v)!={'seconds','margin','answer_index','option_logits','peak_allocated_mib'}:raise ValueError('Condition schema mismatch')
        for k in ('seconds','margin','peak_allocated_mib'):finite(v[k])
        if v['seconds']<=0 or v['peak_allocated_mib']<=0:raise ValueError('Nonpositive time/memory')
        if type(v['answer_index']) is not int or v['answer_index'] not in (0,1) or not isinstance(v['option_logits'],list) or len(v['option_logits'])!=2:raise ValueError('Choice output schema mismatch')
        for z in v['option_logits']:finite(z)
        logits=v['option_logits'];want=0 if logits[0]>=logits[1] else 1
        if want!=v['answer_index'] or abs((logits[gold]-logits[1-gold])-v['margin'])>1e-5:raise ValueError('Stored answer/margin is inconsistent with option logits')


def load_complete(new_dir, old_dir, split_path, expected_hashes=None, runner_sha=None, reference_hashes=None):
    if digest(split_path)!=SPLIT_SHA:raise ValueError('Frozen split hash mismatch')
    split=json.loads(Path(split_path).read_text())['tasks'];loaded={};common=None
    for short,task,old_names in TASKS:
        cohort=split[task]['test'];n=134 if short=='AA' else 86
        if len(cohort)!=n or len(set(cohort))!=n:raise ValueError('Frozen test size mismatch')
        old={};old_files=[]
        for name in old_names:
            p=Path(old_dir)/name;m,rs=read_strict(p)
            if reference_hashes is not None and reference_hashes.get(name)!=digest(p):raise ValueError('Old reference bytes differ from frozen published provenance')
            for k,v in {'task':task,'split_sha256':SPLIT_SHA,'readout':'fp32_lm_head','pair':'q2l:Action Antonym'}.items():
                if m.get(k)!=v:raise ValueError('Old reference metadata mismatch: '+k)
            if m.get('variant','oo')!='oo':raise ValueError('Old reference must use original order')
            for r in rs:
                if r['video'] in old:raise ValueError('Duplicate old reference video')
                finite(r['base_margin'])
                if type(r.get('gold_index')) is not int or r['gold_index'] not in (0,1) or r.get('n_options')!=2:raise ValueError('Invalid old reference choices')
                old[r['video']]=r
            old_files.append({'name':p.name,'sha256':digest(p)})
        if set(old)!=set(cohort):raise ValueError('Old reference cohort incomplete')
        rows={};files=[]
        for p in sorted(Path(new_dir).glob(f'drop_{short}_*.jsonl')):
            m,rs=read_strict(p)
            contract={'script':'flow_token_drop_accuracy','task':task,'part':'test','skip':0,'n':n,'conditions':CONDITIONS,
                      'first_pruned_layer_zero_based':20,'frames':8,'pooling':[8,12,12],'precision':'bf16 model / fp32 lm_head',
                      'cache':False,'seed':0,'split_sha256':SPLIT_SHA}
            for k,v in contract.items():
                if m.get(k)!=v:raise ValueError('New metadata mismatch: '+k)
            same={k:m.get(k) for k in ('torch','transformers','gpu','model_config_sha256','model_index_sha256','model_utils_sha256')}
            if any(v is None for v in same.values()):raise ValueError('Runtime/model provenance absent')
            if common is None:common=same
            elif same!=common:raise ValueError('Incompatible runtime/model provenance across shards/tasks')
            if expected_hashes:
                for k,v in expected_hashes.items():
                    if m.get(k)!=v:raise ValueError('Current pinned model/code hash mismatch: '+k)
            if runner_sha and m.get('script_sha256')!=runner_sha:raise ValueError('Runner source hash mismatch')
            for r in rs:
                vid=r['video']
                if vid not in old or vid in rows:raise ValueError('Unknown/duplicate new video')
                validate_new_row(r,cohort.index(vid),old[vid]['gold_index']);rows[vid]=r
            files.append({'name':p.name,'sha256':digest(p)})
        if set(rows)!=set(cohort):raise ValueError(f'{short}: incomplete frozen cohort ({len(rows)}/{n})')
        loaded[short]={'new':rows,'old':old,'files':files,'old_files':old_files,'runtime_model_provenance':dict(common)}
    # All 220 are complete and schema-valid before the caller estimates any effect.
    return loaded


def numerical_consistency(rows):
    option_errors=[max(abs(x-y) for x,y in zip(r["conditions"]["drop_video"]["option_logits"],r["conditions"]["block_video_keys"]["option_logits"])) for r in rows]
    margin_errors=[abs(r["conditions"]["drop_video"]["margin"]-r["conditions"]["block_video_keys"]["margin"]) for r in rows]
    return {"answers_differ":sum(r["conditions"]["drop_video"]["answer_index"]!=r["conditions"]["block_video_keys"]["answer_index"] for r in rows),
            "max_margin_abs_error_nat":max(margin_errors),"n_margin_abs_error_over_0_02":sum(v>0.02 for v in margin_errors),
            "max_option_logit_abs_diff_diagnostic":max(option_errors),"n_option_logit_abs_diff_over_0_02_diagnostic":sum(v>0.02 for v in option_errors)}
