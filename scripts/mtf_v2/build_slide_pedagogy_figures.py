"""Render illustrative attention and sample-flow diagrams; no observed values inferred."""
import argparse,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise SystemExit('Refusing to overwrite existing figure directory')
a.out.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
fnt=str(a.font);font_manager.fontManager.addfont(fnt)
plt.rcParams['font.family']=font_manager.FontProperties(fname=fnt).get_name()
BLUE='#2F5D8A';GRAY='#A1A6AC'
def base(h):
 f,ax=plt.subplots(figsize=(12,h));ax.set_xlim(0,12);ax.set_ylim(0,h);ax.axis('off');return f,ax
def box(ax,x,y,w,h,t,fs=26):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',fc='#F4F6F8',ec='#B5C2CE'))
 ax.text(x+w/2,y+h/2,t,fontsize=fs,ha='center',va='center',color='#222')
def arrow(ax,xy,xy2,lw=3):ax.annotate('',xy2,xy,arrowprops={'arrowstyle':'->','color':BLUE,'lw':lw})
f,ax=base(3.7)
for y,t,w in [(2.55,'映像のトークン1',5), (1.45,'映像のトークン2',3),(.35,'文章のトークン',1.5)]:
 box(ax,.15,y,4,.65,t,24);arrow(ax,(4.25,y+.325),(8,1.78),w)
box(ax,8.1,1.25,3.5,1.1,'質問のトークン',26)
for y,t in [(2.95,'重み 0.6'),(1.98,'0.3'),(.70,'0.1')]:ax.text(5.35,y,t,fontsize=24,ha='center',va='center',bbox={'facecolor':'white','edgecolor':'none','pad':1})
ax.text(11.6,3.4,'1ヘッドの例（説明用）',fontsize=22,ha='right')
f.savefig(a.out/'attention_example.png',dpi=180,bbox_inches='tight',pad_inches=.12);plt.close(f)
f,ax=base(4.5)
box(ax,.1,1.5,3.5,1.5,'選抜：30動画\nAction Antonym',24)
box(ax,4.2,1.6,2.1,1.3,'上位10\nを固定',26)
arrow(ax,(3.68,2.25),(4.12,2.25))
box(ax,7.35,2.65,4.5,1.35,'比較：156動画\nAction Antonym',24)
box(ax,7.35,.25,4.5,1.35,'転用：69動画\nScene Transition',24)
arrow(ax,(6.4,2.25),(7.25,3.25));arrow(ax,(6.4,2.25),(7.25,.95))
ax.text(.1,.55,'選抜用では\n1ヘッドずつ評価',fontsize=22,va='center')
ax.text(9.55,2.15,'無作為10組と比較',fontsize=22,ha='center')
f.savefig(a.out/'sample_flow.png',dpi=180,bbox_inches='tight',pad_inches=.12);plt.close(f)
