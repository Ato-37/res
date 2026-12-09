import json,sys,math
import numpy as np
from scipy import stats
O=sys.argv[1]
sets={"AS":["test_AS.jsonl"],"MD":["test_MD.jsonl","test_MD_resume_20261209.jsonl"],"OC":["test_OC.jsonl","test_OC_resume_20261209.jsonl"]}
ps=[];res=[]
for t,fs in sets.items():
    rows={};metas=[]
    for f in fs:
        L=open(f"{O}/{f}").read().strip().split("\n");metas.append(json.loads(L[0])["meta"])
        for l in L[1:]:
            r=json.loads(l); assert r["video"] not in rows, ("dup",r["video"]); rows[r["video"]]=r
    coh=metas[0]["cohort"]; assert set(coh)==set(rows), (t,len(coh),len(rows))
    assert len({m["mc_sets_sha256"] for m in metas})==1 and len({m["script_sha256"] for m in metas})==1
    for p in ("q2l","v2q"):
        con=[];full=[]
        for r in rows.values():
            f=r["fmt"]["mc"];b=f["normal"]["lpt"];c=f["cells"][p]
            d=lambda k:abs(c[k]["lpt"]-b)
            full.append(d("full")); con.append(np.mean([d(f"restore_lm{i}") for i in range(10)])-d("restore_top10"))
        con=np.array(con);tt=stats.ttest_1samp(con,0);ci=stats.t.interval(.95,len(con)-1,con.mean(),stats.sem(con))
        ps.append(tt.pvalue);res.append((t,p,len(con),np.mean(full),con.mean(),ci))
o=np.argsort(ps);m=len(ps);h=np.zeros(m);run=0
for k,i in enumerate(o): run=max(run,min(1,(m-k)*ps[i])); h[i]=run
for (t,p,n,fu,cm,ci),hp in zip(res,h): print(t,p,n,f"full {fu:.3f} con {cm:+.3f} [{ci[0]:.3f},{ci[1]:.3f}] holm {hp:.2g}")
