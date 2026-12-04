"""Regenerate the expanded thesis presentation diagrams and dev-result figures.
No video media are read or exported. Use a fresh output directory.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'))
args=p.parse_args()
output_dir=args.out
if output_dir.exists() and any(output_dir.iterdir()):
    raise SystemExit('Refusing to overwrite existing figure directory')
output_dir.mkdir(parents=True,exist_ok=True)

import os
os.environ['MPLCONFIGDIR']=str(output_dir/'mpl-cache')
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,Polygon,Circle
font=str(args.font);font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':23,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
o=output_dir;r=Path.home()/'external/mtf_v2/outputs';blue='#2F5D8A';gray='#A1A6AC';red='#BA3333'
def save(f,n):
 f.savefig(o/(n+'.png'),dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(f)
def rows(fn):return [x for x in map(json.loads,(r/fn).read_text().splitlines()) if 'video' in x]
def vals(task,path):
 fn=f'hc_knock_{task}_{path}_20261130'+('_merged' if (task,path)==('AA','v2q') else '')+'.jsonl'
 d=rows(fn)
 def rate(k):return 100*np.mean([(x['base_margin']>0)!=(x['base_margin']+x['d'][k]>0) for x in d])
 return [rate('full'),rate('restore_top10'),np.mean([rate(f'restore_lm{j}') for j in range(10)])]
for path in ['q2l','v2q']:
 f,a=plt.subplots(figsize=(10,4.4));v=vals('AA',path)
 a.barh([2,1,0],v,color=[gray,blue,gray],height=.52)
 for y,x in zip([2,1,0],v):a.text(x+1,y,f'{x:.1f}%',va='center',fontsize=27)
 a.set_yticks([2,1,0],['経路を全遮断','選抜10を復元','無作為10を復元']);a.set_xlim(0,51);a.set_xticks([0,20,40],['0%','20%','40%']);a.set_xlabel('通常の回答から変わった動画の割合',labelpad=15);save(f,'AA_'+path)
f,axs=plt.subplots(1,2,figsize=(12,4.6),sharex=True)
for a,p,t in zip(axs,['q2l','v2q'],['質問→末尾','動画→質問']):
 v=vals('ST',p);a.barh([2,1,0],v,color=[gray,blue,gray],height=.55)
 for y,x in zip([2,1,0],v):a.text(x+.6,y,f'{x:.1f}%',va='center',fontsize=23)
 a.set_yticks([2,1,0],['全遮断','選抜10','無作為10']);a.set_xlim(0,35);a.set_xticks([0,10,20,30],['0%','10%','20%','30%']);a.set_title(t,pad=24,color=blue)
f.subplots_adjust(wspace=.55);save(f,'ST')
f,a=plt.subplots(figsize=(10,4.1));a.bar(['全接続','有効経路','無作為'],[51.5,51.2,40.1],color=[gray,blue,gray],width=.5)
for i,v in enumerate([51.5,51.2,40.1]):a.text(i,v+1,f'{v}%',ha='center',fontsize=28)
a.set_ylim(0,65);a.set_ylabel('TVBenchの正解率');a.set_yticks([0,20,40,60],['0%','20%','40%','60%']);save(f,'paper_accuracy')
f,a=plt.subplots(figsize=(11,3.8));m=np.array([[-11.1,-6.3,-.2,0],[-15.1,-21.5,-5.6,-.2],[-1.2,-4.5,-19.3,-15.1]])
a.imshow(-m,cmap='Blues',aspect='auto',vmin=0,vmax=22)
for i in range(3):
 for j in range(4):a.text(j,i,f'{m[i,j]:.1f}%',ha='center',va='center',color='white' if m[i,j]<-10 else '#222',fontsize=25)
a.set_xticks(range(4),['6–10層','11–15層','16–20層','21–25層']);a.set_yticks(range(3),['フレーム間','動画→質問','質問→末尾']);a.tick_params(length=0);save(f,'paper_heatmap')
f,a=plt.subplots(figsize=(11,3.5));
for y,start,width,lab in [(2,6,10,'6–15層'),(1,6,15,'6–20層'),(0,16,10,'16–25層')]:a.barh(y,width,left=start-.5,height=.5,color=blue);a.text(start+width+.2,y,lab,va='center',fontsize=24)
a.set_xlim(.5,35);a.set_xticks([1,6,15,20,25,32]);a.set_yticks([2,1,0],['フレーム間','動画→質問','質問→末尾']);a.set_xlabel('モデルの層（全32層）');save(f,'paper_layers')
# Position counts: independent unit is 12 videos, each with four orderings.
f,a=plt.subplots(figsize=(10,4.2));a.bar(['通常','質問→末尾を全遮断','選抜10を復元'],[29,46,30],color=[gray,gray,blue],width=.5)
for i,v in enumerate([29,46,30]):a.text(i,v+1,f'{v}/48',ha='center',fontsize=29)
a.set_ylim(0,55);a.set_ylabel('2番目の選択肢を選んだ回数');save(f,'position_counts')
# Curves: one shared legend outside plots, no title/legend collision.
f,axs=plt.subplots(1,2,figsize=(12,4.0),sharey=True)
for a,path,title in zip(axs,['q2l','v2q'],['質問→末尾：候補320ヘッド','動画→質問：候補480ヘッド']):
 d=[x for x in map(json.loads,(r/f'curve_{path}_20261202.jsonl').read_text().splitlines()) if x.get('stage')=='curve'];x=np.arange(len(d))
 a.plot(x,[z['R']*100 for z in d],'-o',c=blue,lw=3,label='選抜順に復元')
 for j in range(2):a.plot(x,[z['random'][j][0]*100 for z in d],':',c='#888',lw=2,label='無作為（2組）' if not j else None)
 a.set_title(title,pad=18,fontsize=21);a.set_xticks(x,[z['k'] for z in d]);a.set_ylim(-15,105);a.axhline(0,c='#CCC');a.set_xlabel('戻すヘッド数',labelpad=12)
axs[0].set_ylabel('ロジット差の復元率（本研究の定義）');f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,1.13),frameon=False,ncol=2,fontsize=21);f.subplots_adjust(wspace=.3);save(f,'curves')
f,a=plt.subplots(figsize=(10,4.0));means=np.array([1.91,.49,1.16,.38]);lo=np.array([1.65,.23,.89,.14]);hi=np.array([2.17,.76,1.43,.63]);y=[3,2,1,0]
a.errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',color=blue,capsize=6,lw=3,ms=10);a.axvline(0,c='#777',ls='--');a.set_yticks(y,['動作・質問→末尾','動作・動画→質問','場面・質問→末尾','場面・動画→質問']);a.set_xlim(-.1,2.5);a.set_xlabel('無作為より通常のロジット差に近づいた量');save(f,'primary_stats')
f,a=plt.subplots(figsize=(10,3.0));a.errorbar([.065,.094],[1,0],xerr=[[.125,.069],[.125,.068]],fmt='o',color=blue,capsize=6,lw=3,ms=10);a.axvline(0,c='#777',ls='--');a.set_yticks([1,0],['Action Antonym','Scene Transition']);a.set_xlim(-.1,.23);a.set_xlabel('無作為より通常のロジット差に近づいた量');save(f,'ff_stats')
# Main prerequisite is an observable response-change rate; inference remains in supplement.
full=[]
for p in ['ff','v2q','q2l']:
 fn=f'hc_knock_AA_{p}_'+('20261202' if p=='ff' else '20261130')+('_merged' if p=='v2q' else '')+'.jsonl'
 d=rows(fn);full.append(100*np.mean([(z['base_margin']>0)!=(z['base_margin']+z['d']['full']>0) for z in d]))
f,a=plt.subplots(figsize=(10,3.8));a.barh([2,1,0],full,color=gray,height=.52)
for y,v in zip([2,1,0],full):a.text(v+1,y,f'{v:.1f}%',va='center',fontsize=26)
a.set_yticks([2,1,0],['フレーム間を遮断','動画→質問を遮断','質問→末尾を遮断']);a.set_xlim(0,52);a.set_xticks([0,20,40],['0%','20%','40%']);a.set_xlabel('通常の回答から変わった動画の割合');save(f,'range_answer_change')
(o/'counts.json').write_text(json.dumps({'AA_q2l':vals('AA','q2l'),'AA_v2q':vals('AA','v2q'),'ST_q2l':vals('ST','q2l'),'ST_v2q':vals('ST','v2q'),'full_path_AA':full},indent=2))
print('Built result figures')

from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

def base(h=3.7):
 f,a=plt.subplots(figsize=(12,h));a.set_xlim(0,12);a.set_ylim(0,h);a.axis('off');return f,a

def tx(a,x,y,s,fs=28,c='#222',ha='center'):a.text(x,y,s,ha=ha,va='center',fontsize=fs,color=c)
def box(a,x,y,w,h,s,fs=28):a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',fc='#F4F6F8',ec='#B5C2CE'));tx(a,x+w/2,y+h/2,s,fs)
def ar(a,x,y,x2,y2,c=blue):a.annotate('',(x2,y2),(x,y),arrowprops={'arrowstyle':'->','color':c,'lw':3})
f,a=base(3.7)
box(a,.1,.7,2.4,2.4,'注意スコア\n−0.51\n−1.20\n−2.30',26)
box(a,3.15,.7,2.4,2.4,'マスク\n2番目に\n−∞を加算',27)
box(a,6.2,.7,2.4,2.4,'softmax\n合計を1に\nする処理',27)
box(a,9.25,.7,2.4,2.4,'注意重み\n0.857\n0\n0.143',26)
for x in [2.55,5.6,8.65]:ar(a,x,1.9,x+.5,1.9)
tx(a,6,.25,'説明用の数値：2番目への重みが0になる',25)
save(f,'attention_knockout')
f,a=base(4.9)
for y,lab in [(4.05,'フレーム間'),(2.5,'動画→質問'),(.95,'質問→末尾')]:tx(a,.1,y,lab,30,ha='left')
for x,lab in [(3.7,'フレーム1'),(6.6,'フレーム2'),(9.5,'フレーム3')]:box(a,x,3.7,2.15,.7,lab,26)
ar(a,5.9,4.05,6.55,4.05);ar(a,8.8,4.05,9.45,4.05);a.annotate('',(10.55,4.4),(4.75,4.4),arrowprops={'arrowstyle':'->','connectionstyle':'arc3,rad=-.10','color':blue,'lw':3})
box(a,3.7,1.9,4.8,1.2,'全フレームの\n動画トークン',26);ar(a,8.6,2.5,9.3,2.5);box(a,9.4,1.9,2.2,1.2,'質問・\n選択肢',25)
box(a,3.7,.55,4.8,.8,'質問・選択肢',28);ar(a,8.6,.95,9.3,.95);box(a,9.4,.55,2.2,.8,'末尾',29)
save(f,'three_paths')
f,a=base(3.7)
for x,s in [(.15,'経路全体\nを遮断'),(2.6,'1ヘッド\nだけ戻す'),(5.05,'差の変化\nを記録'),(7.5,'全候補を\n順位付け'),(9.95,'上位10\nを固定')]:box(a,x,1.4,1.9,1.6,s,25)
for x in [2.1,4.55,7,9.45]:ar(a,x,2.2,x+.4,2.2)
tx(a,6,.55,'選抜用の30動画で平均し、ヘッドごとに点を付ける',27)
save(f,'head_selection_workflow')
f,a=base(3.7)
box(a,.3,1.0,5.2,2.25,'',29);box(a,6.5,1.0,5.2,2.25,'',29)
tx(a,2.9,3.55,'入れ替え前',29);tx(a,9.1,3.55,'両方を入れ替え',29)
tx(a,2.9,2.65,'1番目　A：脱ぐ',28);tx(a,2.9,1.65,'2番目　B：着る',28,c=blue)
tx(a,9.1,2.65,'1番目　B：着る',28);tx(a,9.1,1.65,'2番目　A：脱ぐ',28,c=blue)
tx(a,6,.4,'選ぶ動作が変わっても、2番目を選び続ける（説明用）',27)
save(f,'position_bias')
f,a=base(2.8)
for j,label in enumerate(['着ている','袖から腕を抜く','上着を手に持つ']):
 x=1.8+j*4.2;a.add_patch(Circle((x,2.1),.18,fc='#D8D8D8',ec='#777'));a.plot([x,x],[1.05,1.9],c='#777',lw=7);a.plot([x,x-.5],[1.1,.55],c='#777',lw=5);a.plot([x,x+.5],[1.1,.55],c='#777',lw=5)
 if j==0:
  a.add_patch(Polygon([(x-.45,1.85),(x+.45,1.85),(x+.55,1.05),(x-.55,1.05)],fc=blue));a.plot([x-.45,x-.8],[1.8,1.3],c=blue,lw=14);a.plot([x+.45,x+.8],[1.8,1.3],c=blue,lw=14)
 elif j==1:
  a.add_patch(Polygon([(x+.1,1.85),(x+.8,1.5),(x+.4,.95),(x-.2,1.2)],fc=blue));a.plot([x-.1,x-.8],[1.7,1.9],c='#777',lw=6)
 else:
  a.plot([x,x+.8],[1.65,1.4],c='#777',lw=6);a.add_patch(Polygon([(x+.65,1.4),(x+1.1,1.35),(x+1.0,.7),(x+.45,.75)],fc=blue))
 tx(a,x,.1,label,29)
for x in [3.2,7.4]:ar(a,x,1.4,x+.9,1.4)
save(f,'coat_sequence')
# Full-size single-task figures improve label sizes.
for task in ['ST']:
 for path in ['q2l','v2q']:
  f,a=plt.subplots(figsize=(10,4.4));v=vals(task,path);a.barh([2,1,0],v,color=[gray,blue,gray],height=.52)
  for y,x in zip([2,1,0],v):a.text(x+1,y,f'{x:.1f}%',va='center',fontsize=27)
  a.set_yticks([2,1,0],['経路を全遮断','選抜10を復元','無作為10を復元']);a.set_xlim(0,40);a.set_xticks([0,10,20,30],['0%','10%','20%','30%']);a.set_xlabel('通常の回答から変わった動画の割合',labelpad=15);save(f,task+'_'+path)
for path in ['q2l','v2q']:
 f,a=plt.subplots(figsize=(10,4.3));d=[x for x in map(json.loads,(r/f'curve_{path}_20261202.jsonl').read_text().splitlines()) if x.get('stage')=='curve'];x=np.arange(len(d))
 a.plot(x,[z['R']*100 for z in d],'-o',c=blue,lw=3,label='選抜順に復元')
 for j in range(2):a.plot(x,[z['random'][j][0]*100 for z in d],':',c='#888',lw=2,label='無作為（2組）' if j==0 else None)
 a.set_xticks(x,[z['k'] for z in d]);a.set_ylim(-15,105);a.axhline(0,c='#CCC');a.set_xlabel('戻すヘッド数');a.set_ylabel('ロジット差の復元率（%）');a.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,fontsize=23);save(f,'curve_'+path)
print('clear diagrams ready')
for task in ['AA','ST']:
 for path in ['q2l','v2q']:
  f,a=plt.subplots(figsize=(12.8,3.4));v=vals(task,path)
  a.barh([2,1,0],v,color=[gray,blue,gray],height=.5)
  for y,z in zip([2,1,0],v):a.text(z+.8,y,f'{z:.1f}%',va='center',fontsize=33)
  a.set_yticks([2,1,0],['経路を全遮断','選抜10を復元','無作為10を復元'],fontsize=30);a.set_xlim(0,51 if task=='AA' else 35);a.set_xticks([0,20,40] if task=='AA' else [0,10,20,30]);a.tick_params(axis='x',labelsize=28);a.set_xlabel('通常の回答から変わった動画の割合（%）',fontsize=28);save(f,'large_'+task+'_'+path)
for path in ['q2l','v2q']:
 f,a=plt.subplots(figsize=(12.8,3.3));d=[x for x in map(json.loads,(r/f'curve_{path}_20261202.jsonl').read_text().splitlines()) if x.get('stage')=='curve'];x=np.arange(len(d))
 a.plot(x,[z['R']*100 for z in d],'-o',c=blue,lw=3,ms=8)
 for j in range(2):a.plot(x,[z['random'][j][0]*100 for z in d],':',c='#888',lw=2)
 a.set_xticks(x,[z['k'] for z in d],fontsize=29);a.tick_params(axis='y',labelsize=29);a.set_ylim(-15,105);a.axhline(0,c='#CCC');save(f,'large_curve_'+path)
f,a=plt.subplots(figsize=(12.8,3.4));a.bar(['通常','質問→末尾を全遮断','選抜10を復元'],[29,46,30],color=[gray,gray,blue],width=.5)
for i,v in enumerate([29,46,30]):a.text(i,v+1,f'{v}/48',ha='center',fontsize=34)
a.set_ylim(0,56);a.tick_params(axis='both',labelsize=29);save(f,'large_position_counts')
rp=json.loads((Path.home()/'res_mtf_local/results/mtf_slide_review_20261204.json').read_text())['source_recalculation']
keys=['AA_q2l','AA_v2q','ST_q2l','ST_v2q'];labels=['動作・質問→末尾','動作・動画→質問','場面・質問→末尾','場面・動画→質問']
f,a=plt.subplots(figsize=(11,4.6));a.axvline(0,c='#777',ls='--');
for y,k in zip([3,2,1,0],keys):
 v=rp[k]['primary'];m=v['mean'];lo,hi=v['bonferroni4_t_interval'];a.errorbar([m],[y],xerr=[[m-lo],[hi-m]],fmt='o',c=blue,lw=3,capsize=5,ms=10);a.text(2.38,y,f'{m:.2f} [{lo:.2f}, {hi:.2f}]',va='center',fontsize=25)
a.set_yticks([3,2,1,0],labels,fontsize=25);a.set_xlim(-.1,4.15);a.set_xticks([0,1,2]);a.set_xlabel('無作為より通常に近づいた量（ロジット差）',fontsize=24);a.set_ylim(-.5,3.5);f.subplots_adjust(left=.35,right=.99,bottom=.22,top=.99);save(f,'primary_stats')

import hashlib,datetime
source_names=['hc_knock_AA_q2l_20261130.jsonl','hc_knock_AA_v2q_20261130_merged.jsonl','hc_knock_AA_ff_20261202.jsonl','hc_knock_ST_q2l_20261130.jsonl','hc_knock_ST_v2q_20261130.jsonl','curve_q2l_20261202.jsonl','curve_v2q_20261202.jsonl']
manifest={'matplotlib':matplotlib.__version__,'numpy':np.__version__,'font_sha256':hashlib.sha256(args.font.read_bytes()).hexdigest(),'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'sources':{n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in source_names},'figure_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in o.glob('*.png')}}
(o/'generation-manifest.json').write_text(json.dumps(manifest,indent=2))
