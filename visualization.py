"""Three synchronized Tk windows; PIL rendering uses no global key hook."""
import numpy as np
from PIL import Image, ImageDraw

SIZE = 400
BG = (15, 20, 28)
PALETTE = np.array([[235,42,38],[255,157,31],[251,232,72],[35,185,158],[36,89,210],[29,34,105]], dtype=float)


def scale_rgb(depth, lo, hi):
    normalized = np.clip((np.nan_to_num(depth, nan=lo)-lo)/(hi-lo), 0, 1)
    t = normalized*(len(PALETTE)-1)
    rgb = np.stack([np.interp(t, np.arange(len(PALETTE)), PALETTE[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    rgb[~np.isfinite(depth)] = BG
    return rgb


def enlarge(a):
    return Image.fromarray(a).resize((SIZE,SIZE), Image.Resampling.NEAREST)


def render(depth, raw, regions, lo, hi):
    color = enlarge(scale_rgb(depth, lo, hi))
    # Fixed-scale legend: distances outside the chosen interval use endpoint colors.
    legend = Image.new('RGB', (SIZE+74,SIZE), BG)
    legend.paste(color, (0,0))
    values = np.linspace(lo, hi, SIZE-36, dtype=np.float32)[:,None]
    bar = Image.fromarray(scale_rgb(values, lo, hi)).resize((16,SIZE-36))
    legend.paste(bar,(408,18))
    draw = ImageDraw.Draw(legend)
    for f in np.linspace(0,1,6):
        yy = 18+int(f*(SIZE-37))
        draw.text((429,yy-5), str(round(lo+f*(hi-lo))), fill='white')
    draw.text((429,0),'mm',fill='white')
    # Raw ToF codes: not an RGB or IR-intensity frame.
    gray = enlarge(raw).convert('RGB')
    annotated = color.copy()
    draw = ImageDraw.Draw(annotated)
    h,w = depth.shape
    sx,sy = SIZE/w,SIZE/h
    for i,r in enumerate(regions,1):
        x0,y0,x1,y1 = r.bbox
        box = (int(x0*sx),int(y0*sy),int((x1+1)*sx)-1,int((y1+1)*sy)-1)
        draw.rectangle(box, outline='white', width=2)
        label = f'#{i}  {r.near:.0f} mm'
        text_box = draw.textbbox((0,0),label)
        tw = text_box[2]+8
        xx = min(box[0], SIZE-tw)
        yy = max(0, box[1]-19)
        draw.rectangle((xx,yy,xx+tw,yy+18),fill=BG)
        draw.text((xx+4,yy+2),label,fill='white')
        px,py = r.point
        cx,cy = int((px+.5)*sx),int((py+.5)*sy)
        draw.line((cx-5,cy,cx+5,cy),fill='white',width=2)
        draw.line((cx,cy-5,cx,cy+5),fill='white',width=2)
    return legend, annotated, gray
