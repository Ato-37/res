"""Diagram of the original paper's knockout, styled like the thesis deck."""

from PIL import Image, ImageDraw, ImageFont


OUT = "/tmp/mtf-paper-method.png"
FONT = "/mnt/c/Windows/Fonts/YuGothM.ttc"
W, H = 2400, 1000
image = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(image)
label = ImageFont.truetype(FONT, 76)
detail = ImageFont.truetype(FONT, 67)
small = ImageFont.truetype(FONT, 54)
blue, red, ink = "#315F85", "#A94F45", "#232323"
line, pale = "#AEB7BF", "#F4F6F8"


def arrow(x0: int, y: int, x1: int, color: str = blue) -> None:
    draw.line((x0, y, x1 - 30, y), fill=color, width=11)
    draw.polygon(((x1, y), (x1 - 38, y - 23), (x1 - 38, y + 23)), fill=color)


def box(x0: int, y0: int, x1: int, y1: int, title: str) -> None:
    draw.rounded_rectangle((x0, y0, x1, y1), radius=13, fill=pale, outline=line, width=4)
    bounds = draw.textbbox((0, 0), title, font=detail)
    draw.text(((x0 + x1 - bounds[2]) / 2, (y0 + y1 - bounds[3]) / 2 - 3), title, font=detail, fill=ink)


for y in (335, 665):
    draw.line((85, y, 2315, y), fill="#D9DFE3", width=3)

for n, y, title in (("1", 120, "経路を1つ選ぶ"), ("2", 450, "マスクで遮断"), ("3", 780, "同じ回答の確率を測る")):
    draw.ellipse((93, y - 37, 183, y + 53), outline=blue, width=5)
    draw.text((119, y - 38), n, font=detail, fill=blue)
    draw.text((245, y - 40), title, font=label, fill=ink)

# One connection is an example; the preceding slide displays all three paths.
draw.text((1380, 55), "例", font=small, fill="#65727B")
box(1370, 130, 1730, 266, "動画")
arrow(1765, 198, 1935)
box(1970, 130, 2330, 266, "質問")

# Mask before softmax, then the chosen edge has zero attention weight.
draw.text((1330, 407), "注意スコア", font=detail, fill=ink)
draw.text((1710, 407), "+", font=detail, fill=ink)
draw.text((1785, 407), "マスク（−∞）", font=detail, fill=red)
draw.text((1445, 535), "softmax後の重み = 0", font=detail, fill=ink)

# Follow the same original answer under both conditions; no fabricated values.
box(1325, 745, 1735, 890, "遮断前")
arrow(1775, 818, 1910)
box(1945, 745, 2350, 890, "遮断後")
draw.text((1360, 913), "元の回答を固定して比較", font=small, fill="#4C5962")

image.save(OUT)
print(OUT)
