"""Diagram of the original paper's knockout, styled like the thesis deck."""

from PIL import Image, ImageDraw, ImageFont


OUT = "/tmp/mtf-paper-method.png"
FONT = "/mnt/c/Windows/Fonts/YuGothM.ttc"
BOLD_FONT = "/mnt/c/Windows/Fonts/YuGothB.ttc"
W, H = 2400, 1000
image = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(image)
label = ImageFont.truetype(BOLD_FONT, 76)
detail = ImageFont.truetype(FONT, 67)
small = ImageFont.truetype(FONT, 60)
blue, red, ink = "#315F85", "#973E35", "#232323"
line, pale = "#77858F", "#EEF2F5"


def arrow(x0: int, y: int, x1: int, color: str = blue) -> None:
    draw.line((x0, y, x1 - 30, y), fill=color, width=14)
    draw.polygon(((x1, y), (x1 - 38, y - 23), (x1 - 38, y + 23)), fill=color)


def box(x0: int, y0: int, x1: int, y1: int, title: str) -> None:
    draw.rounded_rectangle((x0, y0, x1, y1), radius=13, fill=pale, outline=line, width=8)
    bounds = draw.textbbox((0, 0), title, font=detail)
    draw.text(((x0 + x1 - bounds[2]) / 2, (y0 + y1 - bounds[3]) / 2 - 3), title, font=detail, fill=ink)


for y in (335, 685):
    draw.line((85, y, 2315, y), fill="#AEB8C0", width=5)

for n, y, title in (("1", 120, "経路を1つ選ぶ"), ("2", 450, "対象の接続を遮断"), ("3", 780, "元の回答の確率を比較")):
    draw.ellipse((93, y - 37, 183, y + 53), outline=blue, width=8)
    draw.text((119, y - 38), n, font=detail, fill=blue)
    draw.text((245, y - 40), title, font=label, fill=ink)

# One connection is an example; the preceding slide displays all three paths.
draw.text((1380, 55), "例", font=small, fill="#3E4B54")
box(1370, 130, 1730, 266, "動画")
arrow(1765, 198, 1935)
box(1970, 130, 2330, 266, "質問")

# Show the same connection again so the red cross has an unambiguous target.
draw.text((1300, 359), "softmax前の注意スコアに −∞", font=small, fill=red)
box(1370, 454, 1730, 590, "動画")
arrow(1765, 522, 1935)
draw.line((1817, 489, 1871, 555), fill=red, width=11)
draw.line((1871, 489, 1817, 555), fill=red, width=11)
box(1970, 454, 2330, 590, "質問")
draw.text((1430, 601), "対象の注意重み = 0", font=small, fill=ink)

# Follow the same original answer under both conditions; no fabricated values.
draw.text((1390, 706), "同じ回答を固定して追う", font=small, fill="#34414A")
box(1300, 790, 1735, 935, "遮断なし")
arrow(1775, 862, 1910)
box(1945, 790, 2370, 935, "遮断あり")

image.save(OUT)
print(OUT)
