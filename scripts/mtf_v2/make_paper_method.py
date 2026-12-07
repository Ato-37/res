from PIL import Image, ImageDraw, ImageFont

OUT = '/tmp/mtf-paper-method.png'
W, H = 2400, 700
im = Image.new('RGB', (W, H), '#ffffff')
d = ImageDraw.Draw(im)
font = '/mnt/c/Windows/Fonts/YuGothM.ttc'
f48 = ImageFont.truetype(font, 48)
f42 = ImageFont.truetype(font, 42)
f34 = ImageFont.truetype(font, 34)
blue, red, ink, muted = '#2C668D', '#B65349', '#24343D', '#52616B'
cards = [(25,25,735,525),(845,25,1555,525),(1665,25,2375,525)]
for x0,y0,x1,y1 in cards:
    d.rounded_rectangle((x0,y0,x1,y1), radius=28, fill='#F7F9FA', outline='#C9D4D9', width=3)
for x, n, head in [(65,'1','経路を選ぶ'),(885,'2','マスクで遮断'),(1705,'3','影響を測る')]:
    d.ellipse((x,60,x+80,140), fill=blue)
    d.text((x+24,66), n, font=f48, fill='white')
    d.text((x+105,65), head, font=f48, fill=ink)
# source to target
d.rounded_rectangle((90,245,280,345), radius=16, fill='#E6F0F6', outline=blue, width=3)
d.text((118,265),'動画',font=f48,fill=ink)
d.line((320,295,490,295),fill=blue,width=12)
d.polygon([(490,295),(455,274),(455,316)],fill=blue)
d.rounded_rectangle((525,245,680,345),radius=16,fill='#E6F0F6',outline=blue,width=3)
d.text((545,265),'質問',font=f48,fill=ink)
d.text((108,390),'接続は1種類ずつ調べる',font=f34,fill=muted)
# mask and zero
d.text((930,230),'注意スコア',font=f42,fill=ink)
d.text((1200,230),'＋ (−∞)',font=f42,fill=red)
d.line((940,350,1450,350),fill='#AEBEC7',width=5)
d.text((930,380),'softmax後の重み = 0',font=f42,fill=ink)
# probability comparison
d.text((1725,220),'同じ回答の確率',font=f42,fill=ink)
d.rounded_rectangle((1740,310,1875,385),radius=12,fill=blue)
d.text((1765,320),'前',font=f42,fill='white')
d.line((1900,350,2055,350),fill=red,width=10)
d.polygon([(2055,350),(2018,329),(2018,371)],fill=red)
d.rounded_rectangle((2090,310,2225,385),radius=12,fill=red)
d.text((2115,320),'後',font=f42,fill='white')
d.text((1735,430),'下がる層を探す',font=f34,fill=muted)
for x in (775,1595):
    d.line((x,215,x+50,215),fill='#AEBEC7',width=8)
    d.polygon([(x+50,215),(x+28,200),(x+28,230)],fill='#AEBEC7')
d.text((45,575),'9層幅で位置をずらして遮断 → 5層ごとに平均 → 確率が5%超下がる区間を採用',font=f42,fill=ink)
im.save(OUT)
print(OUT)
