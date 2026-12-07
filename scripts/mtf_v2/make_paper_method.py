"""Large, presentation-sized diagram of Map the Flow's attention knockout."""

from PIL import Image, ImageDraw, ImageFont


OUT = "/tmp/mtf-paper-method.png"
FONT = "/mnt/c/Windows/Fonts/YuGothM.ttc"
W, H = 2400, 1000
image = Image.new("RGB", (W, H), "#ffffff")
draw = ImageDraw.Draw(image)
f_title = ImageFont.truetype(FONT, 72)
f_body = ImageFont.truetype(FONT, 65)
f_small = ImageFont.truetype(FONT, 50)
blue, red, ink = "#2C668D", "#B65349", "#24343D"
light, border = "#F4F7F9", "#CBD7DE"


def row(top: int, number: str, label: str) -> None:
    draw.rounded_rectangle((30, top, 2370, top + 292), radius=24, fill=light, outline=border, width=3)
    draw.ellipse((75, top + 87, 185, top + 197), fill=blue)
    draw.text((108, top + 92), number, font=f_title, fill="white")
    draw.text((235, top + 96), label, font=f_title, fill=ink)


def arrow(x0: int, y: int, x1: int, color: str = blue) -> None:
    draw.line((x0, y, x1 - 30, y), fill=color, width=12)
    draw.polygon(((x1, y), (x1 - 39, y - 24), (x1 - 39, y + 24)), fill=color)


row(15, "1", "経路を1つずつ選ぶ")
draw.rounded_rectangle((1450, 98, 1735, 225), radius=18, fill="white", outline=blue, width=4)
draw.text((1530, 122), "動画", font=f_body, fill=ink)
arrow(1765, 162, 1960)
draw.rounded_rectangle((1990, 98, 2290, 225), radius=18, fill="white", outline=blue, width=4)
draw.text((2070, 122), "質問", font=f_body, fill=ink)
draw.text((1455, 42), "例", font=f_small, fill=ink)

row(353, "2", "マスクで接続を遮断")
draw.text((1350, 445), "注意スコア ＋（−∞）", font=f_body, fill=ink)
arrow(1675, 557, 1840, red)
draw.text((1880, 516), "注意重み 0", font=f_body, fill=red)

row(691, "3", "同じ回答の確率を比較")
draw.rounded_rectangle((1420, 757, 1760, 900), radius=18, fill="white", outline=blue, width=4)
draw.text((1455, 787), "遮断前", font=f_body, fill=ink)
arrow(1790, 827, 1960, red)
draw.rounded_rectangle((1990, 757, 2325, 900), radius=18, fill="white", outline=red, width=4)
draw.text((2025, 787), "遮断後", font=f_body, fill=ink)
draw.text((1440, 921), "元の回答を固定して確率の変化を見る", font=f_small, fill=ink)

image.save(OUT)
print(OUT)
