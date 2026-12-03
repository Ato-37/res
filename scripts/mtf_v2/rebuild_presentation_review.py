import os
os.environ["MPLCONFIGDIR"]="/tmp/slide-review-final/mpl"
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/meiryo.ttc')
plt.rcParams.update({"font.family":font_manager.FontProperties(fname='/mnt/c/Windows/Fonts/meiryo.ttc').get_name(),"font.size":20,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
import argparse
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
out=a.out;out.mkdir(parents=True,exist_ok=True)
root=Path.home()/'external/mtf_v2/outputs';colors={'q2l':'#2F5D8A','v2q':'#2F5D8A','ff':'#2F5D8A'};manifest={}
def read(name):
 p=root/name;manifest[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 return [json.loads(s) for s in p.read_text().splitlines()]
def save(fig,name):
 fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,2.7),sharex=True)
for ax,path in zip(axs,['q2l','v2q']):
 results=[]
 for task in ['AA','ST']:
  fn=f'hc_knock_{task}_{path}_20261130'+('_merged' if (task,path)==('AA','v2q') else '')+'.jsonl'
  rows=[r for r in read(fn) if 'video' in r]
  def rate(key):return 100*np.mean([(r['base_margin']>0)!=(r['base_margin']+r['d'][key]>0) for r in rows])
  results.append([rate('full'),rate('restore_top10'),np.mean([rate('restore_lm'+str(j)) for j in range(10)])])
 for i,vs in enumerate(results):
  for j,v in enumerate(vs):
   y=3.8-i*2-j*.55
   ax.barh(y,v,height=.39,color=colors[path] if j==1 else '#9DA3AA')
   ax.text(v+.6,y,f'{v:.1f}%',va='center',fontsize=16)
 ax.set_yticks([3.8,3.25,2.7,1.8,1.25,.7],['AA 全遮断','AA 上位10','AA 無作為10','ST 全遮断','ST 上位10','ST 無作為10'])
 ax.set_xlim(0,54);ax.set_xticks([0,20,40],['0%','20%','40%'])
 ax.set_title('質問→末尾' if path=='q2l' else '動画→質問',color=colors[path],pad=16)

 ax.set_xlabel('元の回答が変わった割合',fontsize=14)
fig.subplots_adjust(wspace=.7);save(fig,'main')
fig,ax=plt.subplots(figsize=(11,3.1))
m=np.array([-.743,-.750,-.139]);lo=np.array([-1.032,-1.156,-.250]);hi=np.array([-.455,-.344,-.027])
ax.errorbar(m,[2,1,0],xerr=[m-lo,hi-m],fmt='none',ecolor='#5D6268',capsize=5,lw=3)
for x,y,c in zip(m,[2,1,0],[colors['v2q'],colors['q2l'],colors['ff']]):ax.plot(x,y,'o',color=c,ms=10)
ax.axvline(0,color='#555555',ls='--',lw=1.5);ax.set_yticks([2,1,0],['動画→質問（対0）','質問→末尾 − 対照','フレーム間 − 対照'])
ax.set_xlim(-1.35,.15);ax.set_xticks([-1,-.5,0]);ax.set_xlabel('自信の変化（nat）　← 元の選択への自信が低下',fontsize=18)
ax.set_ylim(-.6,2.6);save(fig,'range')
fig,ax=plt.subplots(figsize=(12,3.2))
ax.set_xlim(0,12);ax.set_ylim(0,3.2);ax.axis('off')
for x,t in [(1.35,'動画\n前フレーム'),(4.4,'動画\n後フレーム'),(7.45,'質問・選択肢'),(10.5,'回答直前\n末尾')]:
 ax.add_patch(FancyBboxPatch((x-1.12,1.0),2.24,1.15,boxstyle='round,pad=.04',fc='#E8EFF7',ec='#CBD9E7'))
 ax.text(x,1.575,t,ha='center',va='center',fontsize=20)
for a,b,label in [(2.55,3.2,'フレーム間'),(5.6,6.25,'動画→質問'),(8.65,9.3,'質問→末尾')]:
 ax.annotate('',(b,1.575),(a,1.575),arrowprops={'arrowstyle':'->','lw':3,'color':'#2F5D8A'})
 ax.text((a+b)/2,2.62,label,ha='center',fontsize=18,color='#2F5D8A')
 ax.text((a+b)/2,1.68,'×',ha='center',fontsize=27,color='#BF1A1A')
ax.text(6,.25,'3経路をそれぞれ遮断し、回答への影響を測る',ha='center',fontsize=21)
fig.savefig(out/'knockout.png',dpi=180,bbox_inches='tight',pad_inches=.12);fig.savefig(out/'knockout.pdf',bbox_inches='tight',pad_inches=.12);plt.close(fig)
fig,ax=plt.subplots(figsize=(11,3.6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
for x,t,task,sub in [(.16,'選抜 30動画','Action Antonym','動作の逆を問う'),(.50,'比較 156動画','同じタスク','選抜した10を固定'),(.84,'転用 69動画','Scene Transition','場面の順を問う')]:
 ax.add_patch(FancyBboxPatch((x-.145,.35),.29,.5,boxstyle='round,pad=.01',fc='#E8EFF7',ec='#CBD9E7'))
 ax.text(x,.77,t,ha='center',va='center',fontsize=21)
 ax.text(x,.64,task,ha='center',va='center',fontsize=18)
 ax.text(x,.46,sub,ha='center',va='center',fontsize=18)
for a,b in [(.315,.34),(.655,.68)]:ax.annotate('',(b,.60),(a,.60),arrowprops={'arrowstyle':'->','lw':2})
ax.text(.5,.12,'対照：選抜10と同じ層・同じ個数の無作為ヘッド',ha='center',fontsize=19)
fig.savefig(out/'cohort.png',dpi=180,bbox_inches='tight',pad_inches=.12);fig.savefig(out/'cohort.pdf',bbox_inches='tight',pad_inches=.12);plt.close(fig)
# Replot fixed-head curve; legends are outside the axes.
fig,axs=plt.subplots(1,2,figsize=(12,3.0),sharey=True)
for ax,path in zip(axs,['q2l','v2q']):
 d=[r for r in read('curve_'+path+'_20261202.jsonl') if r.get('stage')=='curve'];x=range(len(d))
 ax.plot(x,[r['R']*100 for r in d],'-o',c=colors[path],lw=3,label='選抜ヘッド')
 for j in range(2):ax.plot(x,[r['random'][j][0]*100 for r in d],':',c='#858B92',lw=2,label='無作為2集合' if j==0 else None)
 ax.set_xticks(list(x),[r['k'] for r in d]);ax.set_ylim(-15,100);ax.axhline(0,c='#CCCCCC');ax.set_xlabel('戻したヘッド数')
 ax.set_title('質問→末尾' if path=='q2l' else '動画→質問',color=colors[path],pad=16)
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.14),frameon=False,fontsize=15,ncol=2)
axs[0].set_ylabel('マージンの回復率（%）');fig.subplots_adjust(wspace=.3);save(fig,'curve')
# Position reference starts at zero and full-block color is neutral.
r=json.load(open(Path.home()/'res_mtf_local/results/mtf_q2l_position_restore_20261203.json'))
counts=[sum(r['second_choice_counts'][k].values()) for k in ['none','q2l_full','q2l_restore10']]
fig,ax=plt.subplots(figsize=(10,3.6));ax.bar(['通常','質問→末尾を全遮断','上位10復元'],counts,color=['#9DA3AA','#9DA3AA',colors['q2l']],width=.5)
for i,v in enumerate(counts):ax.text(i,v+1,f'{v}/48',ha='center',fontsize=22)
ax.set_ylim(0,54);ax.set_ylabel('2番目を選んだ数');save(fig,'position')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
