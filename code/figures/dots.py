# dots.py -- the points of a scatter plot as a picture (transparent ground), so that tens of thousands of them stay light
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from law import *
def dots(name, w, h, xlim, ylim, groups, dpi=1000):
    """groups: (x, y, colour, radius in pt, opacity);  w, h: size in cm -> figs/img/<name>.png"""
    f = plt.figure(figsize=(w / 2.54, h / 2.54), dpi=dpi); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    for x, y, c, r, o in groups: ax.scatter(x, y, s=(2 * r) ** 2, c=c, alpha=o, linewidths=0, rasterized=True)
    os.makedirs(f"{FIG}/img", exist_ok=True); f.savefig(f"{FIG}/img/{name}.png", dpi=dpi, transparent=True); plt.close(f)
    from PIL import Image; q = f"{FIG}/img/{name}.png"; Image.open(q).save(q, dpi=(72, 72))        # the size is set where the picture is placed
def place(pic, name, x0, y0, w, h):
    from PIL import Image; W, H = Image.open(f"{FIG}/img/{name}.png").size; pic.add(f"\\node[inner sep=0pt, anchor=south west] at ({x0:.3f},{y0:.3f}) {{\\includegraphics[bb=0 0 {W} {H}, width={w}cm, height={h}cm]{{figs/img/{name}.png}}}};")
HNAVY, HRED, HGREY = "#1F3A7A", "#C0392B", "#8A8A8A"
