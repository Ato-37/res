"""Rebuild presentation figures from saved per-video experimental outputs."""
import os
os.environ["MPLCONFIGDIR"]="/tmp/slide-figures-dec04/mpl"
import json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("/mnt/c/Windows/Fonts/meiryo.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname="/mnt/c/Windows/Fonts/meiryo.ttc").get_name()
from matplotlib.ticker import PercentFormatter

import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
out=args.out
out.mkdir(parents=True,exist_ok=True)
root=Path.home()/"external/mtf_v2/outputs"
colors={"q2l":"#825300","v2q":"#365F9B","ff":"#247451"}
plt.rcParams.update({"font.size":18,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.titleweight":"bold","savefig.facecolor":"white"})
manifest={}
def rows(name):
 p=root/name
 manifest[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 return [json.loads(s) for s in p.read_text().splitlines()]
def save(fig,name):
 fig.savefig(out/(name+".png"),dpi=180,bbox_inches="tight")
 fig.savefig(out/(name+".pdf"),bbox_inches="tight")
 plt.close(fig)
def change(name):
 rr=[r for r in rows(name) if "video" in r]
 fields=["full","restore_top10"]+[f"restore_lm{i}" for i in range(10)]
 return [np.mean([np.mean([(r["base_margin"]>0)!=(r["base_margin"]+r["d"][f]>0) for r in rr]) for f in ff])*100 for ff in ([fields[0]],[fields[1]],fields[2:])]
fig,axs=plt.subplots(1,2,figsize=(12,4.2),sharex=True)
fig.subplots_adjust(wspace=.65)
for ax,path in zip(axs,["q2l","v2q"]):
 vals=change(f"hc_knock_AA_{path}_20261130"+("_merged" if path=="v2q" else "")+".jsonl")
 ax.barh([2,1,0],vals,color=["#A8ADB3",colors[path],"#A8ADB3"],height=.55)
 ax.set_yticks([2,1,0],["全遮断","上位10復元","無作為10復元"])
 ax.set_xlim(0,55);ax.xaxis.set_major_formatter(PercentFormatter())
 ax.set_title("質問→末尾" if path=="q2l" else "動画→質問",color=colors[path],pad=20)
 for y,v in zip([2,1,0],vals):ax.text(v+.7,y,f"{v:.1f}%",va="center",fontsize=20)
 ax.set_xlabel("元の回答から変わった割合")
save(fig,"answer_changes")
fig,axs=plt.subplots(1,2,figsize=(12,4.2),sharey=True)
for ax,path in zip(axs,["q2l","v2q"]):
 data=[r for r in rows(f"curve_{path}_20261202.jsonl") if r.get("stage")=="curve"]
 
 (out/(path+"_curve_schema.json")).write_text(json.dumps(data,indent=2))
plt.close(fig)
p=Path.home()/"res_mtf_local/results/mtf_q2l_position_restore_20261203.json"
case=json.loads(p.read_text())
manifest["position_summary"]=hashlib.sha256(p.read_bytes()).hexdigest()
counts=[sum(case["second_choice_counts"][x].values()) for x in ["none","q2l_full","q2l_restore10"]]
fig,ax=plt.subplots(figsize=(10,4.2))
ax.bar(["通常","全遮断","上位10復元"],counts,color=["#A8ADB3",colors["q2l"],colors["q2l"]],width=.55)
ax.set_ylim(0,53);ax.set_ylabel("2番目を選んだ数（全48通り）")
for x,y in enumerate(counts):ax.text(x,y+1,f"{y}/48",ha="center",fontsize=23)
save(fig,"position")
# Original-paper values transcribed directly from Table E(b), LLaVA-NeXT7B.
vals=np.array([[-11.1,-6.3,-.2,0],[-15.1,-21.5,-5.6,-.2],[-1.2,-4.5,-19.3,-15.1]])
fig,ax=plt.subplots(figsize=(11,3.4))
im=ax.imshow(vals,cmap="Blues_r",vmin=-22,vmax=0,aspect="auto")
ax.set_xticks(range(4),["L6–10","L11–15","L16–20","L21–25"])
ax.set_yticks(range(3),["フレーム間","動画→質問","質問→末尾"])
for i in range(3):
 for j in range(4):ax.text(j,i,f"{vals[i,j]:.1f}%",ha="center",va="center",color="white" if vals[i,j]<-10 else "#212121",fontsize=21)
save(fig,"paper_heatmap")
fig,ax=plt.subplots(figsize=(11,3.7))
for i,(s,e,p) in enumerate([(6,15,"ff"),(6,20,"v2q"),(16,25,"q2l")]):
 ax.broken_barh([(s-.5,e-s+1)],(2-i-.24,.48),facecolors=colors[p])
 ax.text(e+.7,2-i,f"L{s}–{e}",va="center",fontsize=20,color=colors[p])
ax.set_yticks([2,1,0],["フレーム間","動画→質問","質問→末尾"])
ax.set_xticks([1,6,15,20,25,32]);ax.set_xlim(.5,34);ax.set_xlabel("層（全32層）")
save(fig,"paper_layers")
fig,ax=plt.subplots(figsize=(10,3.7))
vs=[51.5,51.2,40.1]
ax.barh([2,1,0],vs,color=["#A8ADB3","#525960","#C6C9CC"],height=.5)
ax.set_yticks([2,1,0],["全接続（100%）","有効経路（42%）","無作為（42%）"])
ax.set_xlim(0,65);ax.xaxis.set_major_formatter(PercentFormatter());ax.set_xlabel("TVBench 正解率")
for y,v in zip([2,1,0],vs):ax.text(v+1,y,f"{v:.1f}%",va="center",fontsize=22)
save(fig,"paper_accuracy")
(out/"manifest.json").write_text(json.dumps({"local_source_sha256":manifest,"paper_source":"https://arxiv.org/html/2510.13251v2#A5.T5","date":"2026-12-04"},indent=2))

plt.rcParams.update({"font.size":19,"axes.spines.top":False,"axes.spines.right":False})
fig,axs=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
for ax,path,c,title in zip(axs,['q2l','v2q'],['#825300','#365F9B'],['質問→末尾','動画→質問']):
 d=json.load(open(out/(path+'_curve_schema.json')))
 x=np.arange(len(d))
 ax.plot(x,[r['R']*100 for r in d],'-o',color=c,lw=3,ms=7,label='選抜ヘッド')
 for j in range(2):ax.plot(x,[r['random'][j][0]*100 for r in d],':',color='#7E858C',lw=2,label='無作為の2集合' if j==0 else None)
 ax.set_xticks(x,[r['k'] for r in d]);ax.set_ylim(-15,100)
 ax.set_xlabel('戻したヘッド数');ax.set_title(title,color=c,pad=18)
 ax.axhline(0,color='#CCCCCC',lw=1);ax.legend(fontsize=14,frameon=False,loc='upper right')
axs[0].set_ylabel('マージンの回復率（%）')
fig.savefig(out/'curve.png',dpi=180,bbox_inches='tight')
fig.savefig(out/'curve.pdf',bbox_inches='tight')
