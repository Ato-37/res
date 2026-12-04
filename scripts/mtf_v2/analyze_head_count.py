"""Answer-change rate by number of restored heads (q2l, AA dev 156). Joins the new sweep with the earlier run.

Descriptive, post-hoc. Overlapping conditions (full, top5, top10) are compared as a parity check; refuses on a
video-set mismatch or an answer disagreement.
Usage: analyze_head_count.py --old hc_knock_AA_q2l_*.jsonl --new sweep.jsonl --out summary.json
"""
import argparse, json, hashlib
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--old', required=True); ap.add_argument('--new', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
def load(p):
    L = [json.loads(l) for l in open(p)]
    return L[0]['meta'], {r['video']: r for r in L[1:]}
(mo, old), (mn, new) = load(a.old), load(a.new)
assert set(old) == set(new), (len(old), len(new))
assert mo['top'] == mn['top'] and mo['split_sha256'] == mn['split_sha256']
flip = lambda r, k: (r['base_margin'] > 0) != (r['base_margin'] + r['d'][k] > 0)
shared = ['full', 'restore_top5', 'restore_top10']
parity = {k: {'answer_disagreements': sum(flip(old[v], k) != flip(new[v], k) for v in old),
              'max_abs_margin_diff': max(abs(old[v]['base_margin'] + old[v]['d'][k] - new[v]['base_margin'] - new[v]['d'][k]) for v in old)} for k in shared}
assert not any(p['answer_disagreements'] for p in parity.values()), parity
n = len(old); rows = []
for k in range(0, 11):
    key = 'full' if k == 0 else f'restore_top{k}'
    src = new if key in next(iter(new.values()))['d'] else old
    c = sum(flip(r, key) for r in src.values())
    rows.append({'k': k, 'changed': c, 'n': n, 'rate': c / n})
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
out = {'rows': rows, 'parity': parity, 'old_sha256': sha(a.old), 'new_sha256': sha(a.new), 'note': 'post-hoc descriptive; ranking from 30 separate videos'}
json.dump(out, open(a.out, 'x'), indent=1); print(json.dumps(out, indent=1))
