"""Exploratory (post-hoc, uncorrected) breakdown of TOMATO stage 3 by number of options.
Reads the finished tomato.jsonl + cohort_meta.json; no new model run. Unit = base-id cluster.
Usage: analyze_tomato_by_noptions.py --jsonl J --meta M --out OUT.json [--X G30] [--boot 20000] [--seed 20261222]"""
import argparse, json, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument('--jsonl',required=True); ap.add_argument('--meta',required=True)
ap.add_argument('--out',required=True); ap.add_argument('--X',default='G30'); ap.add_argument('--boot',type=int,default=20000); ap.add_argument('--seed',type=int,default=20261222)
a=ap.parse_args()
meta=json.load(open(a.meta)); idx={(m['task'],m['ordinal']):m for m in meta}
rows=[]
for l in open(a.jsonl):
    d=json.loads(l)
    if 'meta' in d or 'orders' not in d: continue
    m=idx[(d['task'],d['video'])]
    if m.get('null_control') and False: pass
    O=d['orders']; g=lambda c:np.mean([o[c]['pred']==o['gold'] for o in O])
    rows.append(dict(n=m['n_options'],cl=m['cluster'],A=g('base'),X=g(a.X),
      ch=np.mean([o[a.X]['pred']!=o['base']['pred'] for o in O]),
      up=sum(o['base']['pred']!=o['gold'] and o[a.X]['pred']==o['gold'] for o in O),
      dn=sum(o['base']['pred']==o['gold'] and o[a.X]['pred']!=o['gold'] for o in O)))
rng=np.random.default_rng(a.seed); out={}
def clus(rs,key):
    cl=sorted({r['cl'] for r in rs}); ci={c:i for i,c in enumerate(cl)}
    s=np.zeros(len(cl)); c=np.zeros(len(cl))
    for r in rs: s[ci[r['cl']]]+=key(r); c[ci[r['cl']]]+=1
    return s,c
def est(rs,key):
    s,c=clus(rs,key); return 100*s.sum()/c.sum(),s,c
for grp,sel in [(f'n={n}',lambda r,n=n:r['n']==n) for n in sorted({r['n'] for r in rows})]+[('all',lambda r:True),('n<=4',lambda r:r['n']<=4),('n>=5',lambda r:r['n']>=5)]:
    rs=[r for r in rows if sel(r)]
    if not rs: continue
    ch=1/np.mean([1/r['n'] for r in rs]) if False else None
    chance=100*np.mean([1/r['n'] for r in rs])
    A=100*np.mean([r['A'] for r in rs]); X=100*np.mean([r['X'] for r in rs])
    e,s,c=est(rs,lambda r:r['X']-r['A']); k=len(s)
    bs=[]; 
    for _ in range(a.boot):
        i=rng.integers(0,k,k); bs.append(100*s[i].sum()/c[i].sum())
    ci=np.percentile(bs,[2.5,97.5])
    sf=[abs(100*(s*rng.choice([-1,1],k)).sum()/c.sum()) for _ in range(a.boot)]
    p=(1+sum(x>=abs(e)-1e-12 for x in sf))/(a.boot+1)
    out[grp]=dict(n_questions=len(rs),n_clusters=k,chance=chance,A=A,X=X,A_minus_chance=A-chance,X_minus_chance=X-chance,
      X_minus_A=e,ci95=[float(ci[0]),float(ci[1])],p_signflip=p,changed_pct=100*np.mean([r['ch'] for r in rs]),
      orders_up=int(sum(r['up'] for r in rs)),orders_down=int(sum(r['dn'] for r in rs)))
    o=out[grp]; print(f"{grp:6s} q={o['n_questions']:4d} cl={o['n_clusters']:3d} chance={chance:5.1f} A={A:5.1f} X={X:5.1f} A-ch={A-chance:+5.1f} X-A={e:+5.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] p={p:.4f} chg={o['changed_pct']:.1f}% up/dn={o['orders_up']}/{o['orders_down']}")
json.dump(out,open(a.out,'w'),indent=1)
