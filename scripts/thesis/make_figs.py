"""Figures for the thesis from results/*.json. Run: ~/external/mtf-venv/bin/python scripts/thesis/make_figs.py (generated 2026-12-21)."""
import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if 'CJK' in f or 'Noto' in f and 'JP' in f or 'IPA' in f: fm.fontManager.addfont(f)
fm.fontManager.addfont('/usr/share/fonts/opentype/ipafont-mincho/ipam.ttf')
names=[f.name for f in fm.fontManager.ttflist]
for c in ['IPAMincho','Noto Sans CJK JP','IPAexGothic','IPAGothic','TakaoGothic','VL Gothic']:
    if c in names: plt.rcParams['font.family']=c; break
BL,GR='#2b6cb0','#a0aec0'
d=json.load(open('results/per_task_chance_20261220.json'))
T=[('Action Antonym','Action\nAntonym'),('Action Sequence','Action\nSequence'),('Scene Transition','Scene\nTransition'),('Object Count','Object\nCount'),('Moving Direction','Moving\nDirection')]
fig,ax=plt.subplots(figsize=(6.4,3.3))
for i,(k,l) in enumerate(T):
    a,c=d[k]['base'],d[k]['C']; ch=d[k]['chance']
    ax.bar(i-0.19,a,0.36,color=GR,label='介入なし' if i==0 else None); ax.bar(i+0.19,c,0.36,color=BL,label='ヘッドへ注入(C)' if i==0 else None)
    ax.hlines(ch,i-0.4,i+0.4,colors='k',linestyles='--',lw=1,label='偶然の水準' if i==0 else None)
    ax.text(i-0.19,a+0.8,f'{a:.1f}',ha='center',fontsize=7); ax.text(i+0.19,c+0.8,f'{c:.1f}',ha='center',fontsize=7)
ax.set_xticks(range(5)); ax.set_xticklabels([l for _,l in T],fontsize=8); ax.set_ylabel('正答率(%)'); ax.set_ylim(0,80); ax.legend(fontsize=7,loc='upper right',ncol=3)
for s in ['top','right']: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('thesis/figs/fig_pertask.pdf'); plt.savefig('thesis/figs/fig_pertask.png',dpi=150); plt.close()
g=json.load(open('results/stage6_gradeval_summary_20261221.json'))['accuracy']
O=[('base','介入なし'),('RG30','ランダム30'),('C','C (10)'),('G10','G10'),('G30','G30')]
fig,ax=plt.subplots(figsize=(5.2,3.0))
for i,(k,l) in enumerate(O):
    ax.bar(i,g[k],0.6,color=GR if k in('base','RG30') else BL); ax.text(i,g[k]+0.5,f'{g[k]:.2f}',ha='center',fontsize=8)
ax.axhline(50,color='k',ls='--',lw=1); ax.text(4.45,50.6,'偶然の水準',ha='right',fontsize=7)
ax.set_xticks(range(5)); ax.set_xticklabels([l for _,l in O],fontsize=8); ax.set_ylabel('正答率(%)'); ax.set_ylim(40,72)
for s in ['top','right']: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('thesis/figs/fig_grad.pdf'); plt.savefig('thesis/figs/fig_grad.png',dpi=150); plt.close()
print('ok')
