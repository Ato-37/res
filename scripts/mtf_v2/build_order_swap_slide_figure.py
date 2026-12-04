"""Render the completed, frozen order-swap follow-up aggregate with matplotlib."""
import argparse,hashlib,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
r=json.loads(a.summary.read_text())['results'];f,ax=plt.subplots(figsize=(12.4,4.25))
for task,ys,head in [('AA',[6.3,5.3,4.3],7.15),('ST',[2.6,1.6,.6],3.45)]:
 d=r['q2l-'+task];ag=d['swapped_order_detail']['baseline_margin_sign_agreement_descriptive'];rates=[100*(1-ag[k]['agree']/ag[k]['n']) for k in ['full_path_block','top10_restore','random_restores_pooled']]
 ax.barh(ys,rates,color=['#A1A6AC','#2F5D8A','#A1A6AC'],height=.73)
 for y,v in zip(ys,rates):ax.text(v+.55,y,f'{v:.1f}%',fontsize=30,va='center')
 name='動作' if task=='AA' else '場面';ax.text(0,head,f'{name}{d["n_videos"]}本：選択肢の内容を逆順にした場合',fontsize=25,va='center')
ax.set_yticks([6.3,5.3,4.3,2.6,1.6,.6],['全遮断','選抜10を復元','無作為10を復元']*2,fontsize=28)
ax.set_ylim(-.15,7.7);ax.set_xlim(0,48);ax.set_xticks([0,10,20,30,40]);ax.tick_params(axis='x',labelsize=25);ax.tick_params(axis='y',length=0);ax.set_xlabel('同じ並びの通常と違う回答になった割合（%）',fontsize=26)
f.subplots_adjust(left=.24,right=.99,bottom=.19,top=.99);f.savefig(a.out/'order_swap.png',dpi=180,bbox_inches='tight',pad_inches=.13);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256((a.out/'order_swap.png').read_bytes()).hexdigest()},indent=2))
