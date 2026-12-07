from PIL import Image, ImageDraw, ImageFont

W,H=2400,700
im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
font='/mnt/c/Windows/Fonts/YuGothM.ttc'
f50=ImageFont.truetype(font,50);f40=ImageFont.truetype(font,40);f34=ImageFont.truetype(font,34)
blue='#2C668D'; ink='#24343D';grid='#C9D4D9'
x0,x1=760,2260; y_axis=580
def xx(layer):return x0+(layer-1)*(x1-x0)/31
for n in [1,6,15,20,25,32]:
 x=xx(n);d.line((x,90,x,555),fill=grid,width=3);d.text((x-20,600),str(n),font=f40,fill=ink)
d.text((600,600),'層',font=f40,fill=ink)
for y,label,a,b in [(160,'フレーム間',6,15),(300,'動画→質問',6,20),(440,'質問→末尾',16,25)]:
 d.text((75,y-10),label,font=f50,fill=ink)
 d.rounded_rectangle((xx(a),y,xx(b),y+85),radius=18,fill=blue)
 d.text((xx(b)+20,y+10),f'{a}–{b}',font=f50,fill=ink)
im.save('/tmp/mtf-paper-layers.png')
