"""Plot the complete frozen-ranking head-count sweep after old/new answer parity."""
import argparse,json,hashlib,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont(str(a.font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(a.font)).get_name(),'axes.spines.top':False,'axes.spines.right':False})
r=json.loads(a.summary.read_text());assert len(r['rows'])==11 and all(x['n']==156 for x in r['rows']);assert all(x['answer_disagreements']==0 for x in r['parity'].values())
xs=[v['k'] for v in r['rows']];ys=[100*v['rate'] for v in r['rows']]
f,ax=plt.subplots(figsize=(12.4,3.8));ax.plot(xs,ys,'o-',color='#2F5D8A',markersize=9,linewidth=2.3,label='選抜順位の上位k個')
# This control is copied from the prior 156-video aggregate, not rerun or interpolated.
old=[json.loads(line) for line in a.old.read_text().splitlines() if line.strip()];assert hashlib.sha256(a.old.read_bytes()).hexdigest()==r['old_sha256'];prior=old[1:];assert len(prior)==len({x['video'] for x in prior})==156
random=100*sum(sum((v['base_margin']>0)!=(v['base_margin']+v['d'][f'restore_lm{i}']>0) for i in range(10))/10 for v in prior)/len(prior);ax.scatter([10],[random],color='#A1A6AC',marker='D',s=90,zorder=4,label='無作為10個（10組平均）');ax.annotate(f'{random:.1f}%',(10,random),xytext=(0,12),textcoords='offset points',ha='center',fontsize=26)
for k in (0,3,6,10):ax.annotate(f'{ys[k]:.1f}%',(k,ys[k]),xytext=(10,6) if k==0 else (0,12),textcoords='offset points',ha='left' if k==0 else 'center',fontsize=26)
ax.set_xticks(range(11));ax.set_xlim(-.5,10.7);ax.set_ylim(0,55);ax.set_yticks([0,10,20,30,40,50]);ax.tick_params(labelsize=26);ax.set_xlabel('戻したヘッド数（0＝経路を全遮断）',fontsize=26);ax.set_ylabel('回答が変わった\n割合（%）',fontsize=26)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),ncol=2,fontsize=26,frameon=False,borderpad=0,borderaxespad=.1,handletextpad=.5,columnspacing=1.1)
f.subplots_adjust(left=.14,right=.98,bottom=.24,top=.82);f.savefig(a.out/'head_count.png',dpi=180);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256((a.out/'head_count.png').read_bytes()).hexdigest()},indent=2))
