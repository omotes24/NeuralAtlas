# fig_width.py -- the width is the size of the sample.  (a) wide layers foretold by the features of narrow layers alone: right answers for places;  (b), (c) siblings: the network with 384 channels, the network with 1,024 channels cut to 384 at random, and the whole of it
from tk import *; from sampledata import *; from shapes import mark
p = Pic("fig_width"); h, w = 3.1, 3.35; X = [0.80, 5.35, 9.45]; pct = lambda v: f"{100 * v:.0f}"
q = np.isfinite(z["right|narrow"][:, 0]); x, y = z["right|narrow"][q, 0], z["right|real"][q, 0]; A = Panel(p, X[0], 0, w, h, (0, .85), (0, .85), (0, .2, .4, .6, .8), (0, .2, .4, .6, .8), "", "幅の狭い層だけの標本 (\\%)", "測定した正解率 (\\%)", ygap=0.62, fmt=pct); p.line([(A.X(0), A.Y(0)), (A.X(.85), A.Y(.85))], "black!70", 0.5)
for a, b, c in zip(x, y, CNN_[q]): mark(p, A.X(a), A.Y(b), "o" if c else "t", "navyc!70!white", 0.55)
print("narrow", q.sum(), cor(y, x).round(3), r2(y, x).round(3))
for i, (fam, s) in enumerate((("DINOv2", "(b) DINOv2"), ("DeiT3", "(c) DeiT3"))):
    B = Panel(p, X[1 + i], 0, w, h, (0, 1), (0, .9), (0, .5, 1), (0, .2, .4, .6, .8), "", "層の深さ $s$", "", ygap=0.50, fmt=lambda v: f"{100 * v:.0f}", xfmt=lambda v: f"{v:g}")
    d, own, cut, whole = z[f"siblings|{fam}|384|1024"].T
    for v, c, st, lw, m in ((whole, "black!50", "", 0.8, "s"), (own, BLUE, "", 1.1, "o"), (cut, RED, "densely dashed", 1.1, "t")): B.line(d, v, color=c, width=lw, style=st); [mark(p, B.X(a), B.Y(b), m, c, 0.8) for a, b in zip(d, v)]
    if i == 0: p.text(B.X(.30), B.Y(.80), "幅1\\,024のまま", "center", color="black!50"); p.text(B.X(.98), B.Y(.36), "幅384", "east", color=BLUE); p.text(B.X(.98), B.Y(.24), "1\\,024から384個", "east", color=RED)
    print(fam, "own", own.round(2), "cut", cut.round(2), "whole", whole.round(2))
for x, s in zip(X, ("(a) 幅768以上の層", "(b) DINOv2", "(c) DeiT3")): p.text(x - (0.62 if x == X[0] else 0.42), h + 0.14, s, "south west", "figlab")
p.end()
