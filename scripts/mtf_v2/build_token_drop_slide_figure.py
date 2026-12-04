"""Plot completed token-drop timing, using per-video medians then the mean."""
import argparse,json,hashlib,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
r=json.loads(a.summary.read_text());assert r['n_requested']==r['n_complete']==8 and r['failures']==0
keys=['standard','noop','block_video_keys','drop_video'];labels=['通常','無操作の対照','動画キーを遮断','動画トークンを削除'];values=[r['mean_of_median_seconds'][k] for k in keys]
f,ax=plt.subplots(figsize=(12.4,4.25));ys=[3,2,1,0];ax.barh(ys,values,color=['#A1A6AC']*3+['#2F5D8A'],height=.66)
for y,v in zip(ys,values):ax.text(v+.035,y,f'{v:.3f}秒',fontsize=30,va='center')
ax.set_yticks(ys,labels,fontsize=28);ax.set_xlim(0,2.65);ax.set_xticks([0,.5,1,1.5,2,2.5]);ax.tick_params(axis='x',labelsize=25);ax.tick_params(axis='y',length=0);ax.set_xlabel('1回の2択採点にかかった時間（秒）',fontsize=26);ax.set_ylim(-.6,3.6)
f.subplots_adjust(left=.31,right=.99,bottom=.20,top=.99);f.savefig(a.out/'token_drop_timing.png',dpi=180,bbox_inches='tight',pad_inches=.13);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256((a.out/'token_drop_timing.png').read_bytes()).hexdigest()},indent=2))
