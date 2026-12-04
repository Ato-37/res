"""Render the frozen heldout summary for the existing thesis presentation."""
import argparse,os,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise SystemExit('Refusing existing output')
a.out.mkdir(parents=True,exist_ok=True);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'font.size':24,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
d=json.loads(a.summary.read_text());BLUE='#2F5D8A';GRAY='#A1A6AC'
def save(f,n):f.savefig(a.out/(n+'.png'),dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(f)
for k,v in d['results'].items():
 ag=v['baseline_margin_sign_agreement_descriptive'];n=v['n_videos']
 rates=[100*(1-ag[x]['agree']/ag[x]['n']) for x in ['full_path_block','top10_restore','random_restores_pooled']]
 f,ax=plt.subplots(figsize=(12.8,3.4));ax.barh([2,1,0],rates,color=[GRAY,BLUE,GRAY],height=.5)
 for y,z in zip([2,1,0],rates):ax.text(z+.8,y,f'{z:.1f}%',va='center',fontsize=33)
 ax.set_yticks([2,1,0],['経路を全遮断','選抜10を復元','無作為10を復元'],fontsize=30);ax.set_xlim(0,51);ax.set_xticks([0,20,40]);ax.tick_params(axis='x',labelsize=28);ax.set_xlabel('通常の回答から変わった動画の割合（%）',fontsize=28);save(f,'heldout_'+k)
f,ax=plt.subplots(figsize=(11,3.8));ax.axvline(0,c='#777',ls='--')
for y,k in zip([3,2,1,0],['q2l-AA','v2q-AA','q2l-ST','v2q-ST']):
 e=d['results'][k]['endpoint'];m=e['mean_nat'];lo,hi=e['bootstrap_percentile_95_nat'];ax.errorbar([m],[y],xerr=[[m-lo],[hi-m]],fmt='o',c=BLUE,lw=3,capsize=5,ms=10);ax.text(2.12,y,f'{m:.2f} [{lo:.2f}, {hi:.2f}]',va='center',fontsize=25)
ax.set_yticks([3,2,1,0],['動作・質問→末尾','動作・動画→質問','場面・質問→末尾','場面・動画→質問'],fontsize=25);ax.set_xlim(-.1,3.85);ax.set_xticks([0,1,2]);ax.set_xlabel('無作為より通常に近づいた量（ロジット差）',fontsize=24);ax.set_ylim(-.5,3.5);f.subplots_adjust(left=.35,right=.99,bottom=.22,top=.99);save(f,'heldout_stats')
f,ax=plt.subplots(figsize=(12,3.6));ax.set_xlim(0,12);ax.set_ylim(0,3.6);ax.axis('off')
def box(x,t,fs=24):
 ax.add_patch(FancyBboxPatch((x,1.05),3.45,2,boxstyle='round,pad=.04',fc='#F4F6F8',ec='#B5C2CE'));ax.text(x+1.725,2.05,t,fontsize=fs,ha='center',va='center')
box(.1,'ヘッド選抜\n動作 30動画');box(4.25,'開発用の比較\n動作156・場面69',23);box(8.4,'今回の固定test\n動作134・場面86',23)
for x in [3.62,7.77]:ax.annotate('',(x+.5,2.05),(x,2.05),arrowprops={'arrowstyle':'->','color':BLUE,'lw':3})
ax.text(1.825,.45,'1ヘッドずつ評価',fontsize=22,ha='center');ax.text(5.975,.45,'経路の判断にも使用',fontsize=22,ha='center');ax.text(10.125,.45,'ヘッドを変更せず評価',fontsize=22,ha='center');save(f,'heldout_flow')
manifest={'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figures':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.out.glob('*.png')}};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
