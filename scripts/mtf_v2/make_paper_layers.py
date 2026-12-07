"""Large, presentation-sized layer ranges reported by Map the Flow."""

from PIL import Image, ImageDraw, ImageFont


OUT = "/tmp/mtf-paper-layers.png"
FONT = "/mnt/c/Windows/Fonts/YuGothM.ttc"
W, H = 2400, 1000
image = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(image)
f_label = ImageFont.truetype(FONT, 78)
f_tick = ImageFont.truetype(FONT, 57)
f_range = ImageFont.truetype(FONT, 67)
blue, ink, grid = "#2C668D", "#24343D", "#CAD6DC"
x0, x1 = 810, 2240


def xx(layer: int) -> float:
    return x0 + (layer - 1) * (x1 - x0) / 31


for layer in (1, 6, 15, 20, 25, 32):
    x = xx(layer)
    draw.line((x, 90, x, 830), fill=grid, width=4)
    draw.text((x - 27, 875), str(layer), font=f_tick, fill=ink)

for y, label, first, last in (
    (140, "フレーム間", 6, 15),
    (385, "動画→質問", 6, 20),
    (630, "質問→末尾", 16, 25),
):
    draw.text((65, y + 30), label, font=f_label, fill=ink)
    draw.rounded_rectangle((xx(first), y, xx(last), y + 155), radius=25, fill=blue)
    draw.text((xx(last) + 25, y + 28), f"{first}–{last}", font=f_range, fill=ink)

draw.text((630, 875), "層", font=f_tick, fill=ink)
image.save(OUT)
print(OUT)
