# tk.py -- small helpers that write TikZ: panels with axes, points, lines, texts (cm); ticks where the numbers are round, linear axes only
from law import *
BLUE, RED, GREY = "navyc", "redc", "greyc"
class Pic:
    def __init__(s, name): s.name, s.o = name, [f"% written by gen/{name}.py", "\\begin{tikzpicture}[x=1cm,y=1cm]"]
    def add(s, *t): s.o += t
    def text(s, x, y, t, anchor="center", size="figsml", color="black", extra=""): s.add(f"\\node[anchor={anchor}, inner sep=1pt, {color}{', ' + extra if extra else ''}] at ({x:.3f},{y:.3f}) {{\\{size} {t}}};")
    def image(s, x, y, file, w, frame=None):  # (x, y): the middle
        s.add(f"\\node[inner sep=0pt{', draw=' + frame + ', line width=0.7pt' if frame else ''}] at ({x:.3f},{y:.3f}) {{\\includegraphics[bb=0 0 256 256, width={w}cm]{{figs/img/{file}.png}}}};")
    def line(s, pts, color="black", width=0.5, style=""): s.add(f"\\draw[{color}, line width={width}pt{', ' + style if style else ''}] " + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts) + ";")
    def dot(s, x, y, color=BLUE, r=0.8, kind="fill", op=None): s.add(f"\\{'fill' if kind == 'fill' else 'draw'}[{color}{', line width=0.5pt, fill=white' if kind != 'fill' else ''}{', opacity=' + str(op) if op else ''}] ({x:.3f},{y:.3f}) circle ({r}pt);")
    def arrow(s, a, b, color="black", width=0.6, style=""): s.add(f"\\draw[-{{Stealth[length=1.5mm]}}, {color}, line width={width}pt{', ' + style if style else ''}] ({a[0]:.3f},{a[1]:.3f}) -- ({b[0]:.3f},{b[1]:.3f});")
    def end(s): s.add("\\end{tikzpicture}"); write(f"{FIG}/{s.name}.tex", "\n".join(s.o) + "\n"); print("written", s.name, len(s.o))
class Panel:
    """axes at (x0, y0), w x h cm, from lo to hi; ticks as given"""
    def __init__(s, pic, x0, y0, w, h, xlim, ylim, xticks, yticks, title="", xlabel="", ylabel="", fmt=lambda v: f"{v:g}", ygap=0.50, xfmt=None):
        s.p, s.x0, s.y0, s.w, s.h, s.xl, s.yl = pic, x0, y0, w, h, xlim, ylim; xfmt = xfmt or fmt
        pic.add(f"\\draw[line width=0.4pt] ({x0:.3f},{y0 + h:.3f}) -- ({x0:.3f},{y0:.3f}) -- ({x0 + w:.3f},{y0:.3f});")
        for v in xticks: X = s.X(v); pic.add(f"\\draw[line width=0.4pt] ({X:.3f},{y0:.3f}) -- ++(0,-0.06) node[below=-0.2mm, inner sep=1.5pt] {{\\figsml {xfmt(v)}}};")
        for v in yticks: Y = s.Y(v); pic.add(f"\\draw[line width=0.4pt] ({x0:.3f},{Y:.3f}) -- ++(-0.06,0) node[left=-0.2mm, inner sep=1pt] {{\\figsml {fmt(v)}}};")
        if title: pic.text(x0 - ygap, y0 + h + 0.16, title, "base west", "figlab")
        if xlabel: pic.text(x0 + w / 2, y0 - 0.34, xlabel, "north")
        if ylabel: pic.add(f"\\node[rotate=90, anchor=south, inner sep=1pt] at ({x0 - ygap + 0.06:.3f},{y0 + h / 2:.3f}) {{\\figsml {ylabel}}};")
    def X(s, v): return s.x0 + (v - s.xl[0]) / (s.xl[1] - s.xl[0]) * s.w
    def Y(s, v): return s.y0 + (v - s.yl[0]) / (s.yl[1] - s.yl[0]) * s.h
    def dots(s, x, y, **k):
        for a, b in zip(x, y): s.p.dot(s.X(a), s.Y(b), **k)
    def line(s, x, y, **k): s.p.line([(s.X(a), s.Y(b)) for a, b in zip(x, y)], **k)
    def text(s, x, y, t, **k): s.p.text(s.X(x), s.Y(y), t, **k)
