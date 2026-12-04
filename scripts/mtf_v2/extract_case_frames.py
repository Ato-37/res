"""Eight evaluation-loader time points of one video, cropped and labelled, plus a one-slide pptx for Slides upload.

The crop is a display aid: the model receives the full frame. Choose --crop to exclude heads/identifying regions and
inspect the output before sharing; check the dataset terms first. Outputs stay outside the repository.
Usage: extract_case_frames.py --video V --out NEW_DIR --font JP_FONT.ttc --crop X1 Y1 X2 Y2
"""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from pptx import Presentation
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--video',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--font',required=True);ap.add_argument('--crop',type=int,nargs=4,required=True);a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
c=cv2.VideoCapture(str(a.video));fr=[]
while True:
    ok,im=c.read()
    if not ok: break
    fr.append(im)
fps=c.get(cv2.CAP_PROP_FPS);seg=(len(fr)-1)/8
idx=[int(seg/2+np.round(seg*i)) for i in range(8)]   # same rule as the evaluation loader (8 segments)
X1,Y1,X2,Y2=a.crop
W,H,L,G=X2-X1,Y2-Y1,48,14
S=Image.new('RGB',(W*4+G*3,(H+L)*2+G),'white');d=ImageDraw.Draw(S);f=ImageFont.truetype(a.font,32)
for k,i in enumerate(idx):
    x,y=(k%4)*(W+G),(k//4)*(H+L+G)
    d.text((x+W/2,y+L/2),f"{'①②③④⑤⑥⑦⑧'[k]} {i/fps:.1f}秒",font=f,fill='#222',anchor='mm')
    S.paste(Image.fromarray(cv2.cvtColor(fr[i][Y1:Y2,X1:X2],cv2.COLOR_BGR2RGB)),(x,y+L))
S.save(a.out/'frames8.png')
P=Presentation();s=P.slides.add_slide(P.slide_layouts[6]);s.shapes.add_picture(str(a.out/'frames8.png'),0,0,width=P.slide_width);P.save(a.out/'frames8.pptx')
(a.out/'manifest.json').write_text(json.dumps({'source_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),'frame_indices_zero_based':idx,'fps':fps,'crop_xyxy':[X1,Y1,X2,Y2],'terms':'https://rose1.ntu.edu.sg/dataset/actionRecognition/'},indent=2))
print(S.size,idx)
