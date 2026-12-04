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
f,ax=plt.subplots(figsize=(9.0,2.85));ax.plot(xs,ys,'o-',color='#2F5D8A',markersize=7,linewidth=2,label='選抜順位の上位k個を戻す')
# This control is copied from the prior 156-video aggregate, not rerun or interpolated.
old=[json.loads(line) for line in a.old.read_text().splitlines() if line.strip()];assert hashlib.sha256(a.old.read_bytes()).hexdigest()==r['old_sha256'];prior=old[1:];assert len(prior)==len({x['video'] for x in prior})==156
random=100*sum(sum((v['base_margin']>0)!=(v['base_margin']+v['d'][f'restore_lm{i}']>0) for i in range(10))/10 for v in prior)/len(prior);ax.scatter([10],[random],color='#A1A6AC',marker='D',s=60,zorder=4,label='無作為10個を戻す（10組平均）');ax.annotate(f'{random:.0f}%',(10,random),xytext=(0,7),textcoords='offset points',ha='center',fontsize=14)
for k,v in zip(xs,ys):ax.annotate(f'{v:.0f}%',(k,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=14)
ax.set_xticks(range(11));ax.set_xlim(-.5,10.5);ax.set_ylim(0,52);ax.set_yticks([0,20,40]);ax.tick_params(labelsize=14);ax.set_xlabel('戻したヘッド数（0＝経路を全遮断）',fontsize=14);ax.set_ylabel('回答が変わった\n割合（%）',fontsize=13)
ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,fontsize=13,frameon=False,borderpad=0,borderaxespad=0)
f.subplots_adjust(left=.11,right=.99,bottom=.2,top=.87);f.savefig(a.out/'head_count.png',dpi=220);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'summary_sha256':hashlib.sha256(a.summary.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256((a.out/'head_count.png').read_bytes()).hexdigest()},indent=2))
