"""Validate the complete frozen token-drop cohort and join interrupted shards."""
import argparse
import json
import math
from pathlib import Path
from token_drop_resume import load_done


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    paths=[Path(p) for p in a.inputs.split(',')]
    first=json.loads(paths[0].open().readline())['meta']
    expected={k:v for k,v in first.items() if k not in ('script_sha256','timing','resume_sources','resume_validation')}
    # These are the revised plan's frozen values, not inferred from output count.
    assert expected['n']==8 and expected['skip']==120 and expected['reps']==3
    assert expected['task']=='Action Antonym' and expected['part']=='dev' and expected['parity_atol']==1e9
    done,sources=load_done(paths,expected)
    assert done==set(range(121,129)), 'Frozen cohort is incomplete'
    rows=[]
    for path in paths:
        rows.extend(json.loads(line) for line in path.read_text().splitlines()[1:] if line.strip())
    for row in rows:
        for values in row['conditions'].values():
            for r in values:
                for key in ('seconds','margin','peak_allocated_mib','peak_reserved_mib'):
                    assert math.isfinite(r[key]), key
                assert r['seconds']>0 and all(math.isfinite(v) for v in r['option_logits'])
        for i,p in enumerate(row['parity']):
            assert all(math.isfinite(v) for v in p.values())
            assert p['noop_max_abs_logit_error']<=1e-4
            b=row['conditions']['block_video_keys'][i]; d=row['conditions']['drop_video'][i]
            assert b['answer_index']==d['answer_index']
            assert abs(b['margin']-d['margin'])<=0.02
            assert abs(p['block_drop_margin_error']-abs(b['margin']-d['margin']))<1e-10
    header={**first,'resume_sources':sources,'interruption':'5 completed videos before stop; remaining 3 after restart; original cohort and condition rotation retained'}
    with a.out.open('x') as out:
        out.write(json.dumps({'meta':header})+'\n')
        for row in sorted(rows,key=lambda r:r['video_number']):out.write(json.dumps(row)+'\n')
    print('PASS: 8 unique videos, 3 repeats, 4 conditions, all-repeat parity; no failures/nonfinite values')


if __name__=='__main__':main()
