"""Regenerate review figures from the frozen aggregate; no model/video data read."""
import argparse,json,os,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise SystemExit('Refusing to overwrite output')
a.out.mkdir(parents=True,exist_ok=True);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
r=json.loads(a.summary.read_text())['results'];blue='#2F5D8A';gray='#A1A6AC'
for path in ['q2l','v2q']:
 f,ax=plt.subplots(figsize=(12.4,4.25))
 for task,ys,head in [('AA',[6.3,5.3,4.3],7.15),('ST',[2.6,1.6,.6],3.45)]:
  d=r[path+'-'+task];ag=d['baseline_margin_sign_agreement_descriptive'];rates=[100*(1-ag[k]['agree']/ag[k]['n']) for k in ['full_path_block','top10_restore','random_restores_pooled']]
  ax.barh(ys,rates,color=[gray,blue,gray],height=.73)
  for y,v in zip(ys,rates):ax.text(v+.55,y,f'{v:.1f}%',fontsize=30,va='center')
  correct=d['correct_counts_gold_margin_positive']['baseline'];acc=100*correct['correct']/correct['n'];name='動作'if task=='AA'else'場面'
  ax.text(0,head,f'{name}{d["n_videos"]}本：通常の正答率{acc:.1f}%、偶然50%',fontsize=25,va='center')
 ax.set_yticks([6.3,5.3,4.3,2.6,1.6,.6],['全遮断','選抜10を復元','無作為10を復元']*2,fontsize=28)
 ax.set_ylim(-.15,7.7);ax.set_xlim(0,46);ax.set_xticks([0,10,20,30,40]);ax.tick_params(axis='x',labelsize=25);ax.tick_params(axis='y',length=0);ax.set_xlabel('通常と違う回答になった割合（%）',fontsize=26)
 f.subplots_adjust(left=.24,right=.99,bottom=.19,top=.99);f.savefig(a.out/f'result_{path}.png',dpi=180,bbox_inches='tight',pad_inches=.13);plt.close(f)
manifest={'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figures':{q.name:hashlib.sha256(q.read_bytes()).hexdigest()for q in a.out.glob('*.png')}};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
