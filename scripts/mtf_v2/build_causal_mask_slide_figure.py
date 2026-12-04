"""Causal-mask schematic and frozen selected-head positions; no effect estimates."""
import argparse,json,hashlib,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True);p.add_argument('--font',type=Path,default=Path('/mnt/c/Windows/Fonts/meiryo.ttc'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);os.environ['MPLCONFIGDIR']=str(a.out/'mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle,Polygon
font_manager.fontManager.addfont(str(a.font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(a.font)).get_name()
selection=json.loads(a.selection.read_text());assert list(selection)==['q2l:Action Antonym'];top={tuple(h) for h in selection['q2l:Action Antonym']['top']};assert len(top)==10 and all(15<=l<25 and 0<=h<32 for l,h in top)
f,ax=plt.subplots(figsize=(12.4,4.3));f.subplots_adjust(0,0,1,1);ax.set(xlim=(0,12.4),ylim=(0,4.3));ax.axis('off');ink='#222222';gray='#D9D9D9';red='#F3D2D2';blue='#2F5D8A'
ax.text(2.7,4.07,'質問→末尾の遮断例',ha='center',va='center',fontsize=27,color=ink)
x0,y0,c=1.4,.55,.95
for row in range(3):
 for col in range(3):
  x=x0+col*c;y=y0+(2-row)*c
  fc=gray if col>row else red if (row,col)==(2,1) else 'white'
  ax.add_patch(Rectangle((x,y),c,c,facecolor=fc,edgecolor='#919191',linewidth=1.2))
  # Video and question contain several positions: only the future triangle is masked.
  # Last is a single query/key position, so its self-edge stays valid.
  if row==col and row<2:
   ax.add_patch(Polygon([(x,y+c),(x+c,y+c),(x+c,y)],facecolor=gray,edgecolor='none'))
   ax.plot([x,x+c],[y+c,y],color='#919191',linewidth=1)
  if (row,col)==(2,1):ax.text(x+c/2,y+c/2,'−∞',ha='center',va='center',fontsize=32,color='#B54F43')
for i,label in enumerate(['動画','質問','末尾']):
 ax.text(x0+(i+.5)*c,3.64,label,ha='center',va='center',fontsize=27,color=ink)
 ax.text(1.18,y0+(2.5-i)*c,label,ha='right',va='center',fontsize=27,color=ink)
ax.text(.14,3.64,'受＼送',fontsize=26,ha='left',va='center',color='#666666')
ax.text(2.75,.18,'灰：未来位置は参照しない',ha='center',va='center',fontsize=26,color='#666666')
ax.text(9.2,4.04,'ヘッドごとに切る・戻す',ha='center',va='center',fontsize=27,color=ink)
ax.text(9.2,3.55,'青＝戻す　薄赤＝遮断',ha='center',va='center',fontsize=27,color=ink)
xg,yg,cw,ch=6.4,.88,.174,.24
for row,layer in enumerate(range(15,25)):
 for h in range(32):
  y=yg+(9-row)*ch;ax.add_patch(Rectangle((xg+h*cw,y),cw-.018,ch-.018,facecolor=blue if (layer,h) in top else red,edgecolor='none'))
ax.text(xg-.08,yg+9.5*ch,'16層',ha='right',va='center',fontsize=27,color=ink)
ax.text(xg-.08,yg+.5*ch,'25層',ha='right',va='center',fontsize=27,color=ink)
ax.text(9.2,.38,'横：各層32ヘッド',ha='center',va='center',fontsize=27,color='#666666')
f.savefig(a.out/'mask_and_heads.png',dpi=180);plt.close(f)
(a.out/'manifest.json').write_text(json.dumps({'selection_sha256':hashlib.sha256(a.selection.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'font_sha256':hashlib.sha256(a.font.read_bytes()).hexdigest(),'diagram':'causal group mask; video/question diagonal blocks have internal triangular causal masks; final-token self-edge is valid; q2l-only highlight; right cells from frozen top10, not effect estimates','image_sha256':hashlib.sha256((a.out/'mask_and_heads.png').read_bytes()).hexdigest()},indent=2))
