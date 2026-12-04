import argparse,json,hashlib,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
s=json.loads(a.summary.read_text());assert s['schema']=='token_drop_accuracy_v2_validated' and s['pooled']['n']==220 and s['pooled']['equivalent_within_margin']
ys=[2,1,0]; labels=['通常','動画キー遮断','動画トークン削除']; keys=['standard','block_video_keys','drop_video']; vals=[s['time']['mean_seconds'][k] for k in keys]
f,ax=plt.subplots(figsize=(12.4,3.9));ax.barh(ys,vals,color=['#9CA2A9','#9CA2A9','#2F5D8A'],height=.58)
for y,v in zip(ys,vals):ax.text(v+.025,y,f'{v:.3f}秒',fontsize=31,va='center')
ax.set_yticks(ys,labels,fontsize=29);ax.set_xlim(0,1.75);ax.set_xticks([0,.5,1,1.5]);ax.tick_params(axis='x',labelsize=24);ax.tick_params(axis='y',length=0);ax.set_xlabel('1回の2択採点にかかった時間（秒）',fontsize=25);ax.set_ylim(-.5,2.5);f.subplots_adjust(left=.33,right=.99,bottom=.21,top=.99)
out=a.out/'token220_timing.png';f.savefig(out,dpi=180,bbox_inches='tight',pad_inches=.13);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'n':220},indent=2))
