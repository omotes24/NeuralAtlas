# fig_similar.py -- how alike two layers of two networks are.  (a) measured against two samples;  (b) layers at the same depth: how many directions the two layers share, by width
from tk import *; from sampledata import *; from dots import dots, place as put, HNAVY
S = z["sim"].astype(float); S = S[np.isfinite(S[:, 1])]; me, bag, pe, pf, de, df, kind = S.T; p = Pic("fig_similar"); h, w = 3.5, 3.5; X1, X2 = 0.80, 6.05; hi = .65
A = Panel(p, X1, 0, w, h, (0, hi), (0, hi), (0, .2, .4, .6), (0, .2, .4, .6), "", "2つの標本の似ている度合い", "2つの層の似ている度合い", ygap=0.62); dots("similar", w, h, (0, hi), (0, hi), [(bag, me, HNAVY, .42, .12)]); put(p, "similar", X1, 0, w, h); p.line([(A.X(0), A.Y(0)), (A.X(hi), A.Y(hi))], RED, 0.7)
B = Panel(p, X2, 0, 5.6, h, (0, 2150), (0, 320), (0, 500, 1000, 1500, 2000), (0, 100, 200, 300), "", "2つの層の幅(幾何平均)", "共通に読める方向の数", ygap=0.66, fmt=lambda v: f"{v:g}", xfmt=lambda v: f"{v:,}".replace(",", "\\,"))
g = np.sqrt(pe * pf); same = np.abs(de - df) < .06; E = [60, 120, 200, 330, 500, 700, 850, 1100, 1700, 2300]; q = [same & (g > a) & (g <= b) for a, b in zip(E, E[1:])]; q = [k for k in q if k.sum() >= 8]; xs = [g[k].mean() for k in q]; Y, Z = me * g, bag * g
for k, x in zip(q, xs): a, b = np.quantile(Y[k], [.25, .75]); p.line([(B.X(x), B.Y(a)), (B.X(x), B.Y(b))], BLUE, 0.7)
B.line(xs, [med(Z[k]) for k in q], color=RED, width=1.2); B.dots(xs, [med(Y[k]) for k in q], color=BLUE, r=1.6); B.text(1500, 160, "標本", anchor="west", color=RED); B.text(1480, 235, "実物", anchor="east", color=BLUE)
print(len(me), "r", cor(me, bag).round(3), "share", r2(me, bag).round(3), "mean", (me - bag).mean().round(3), [(int(x), int(k.sum()), int(med(Y[k])), int(med(Z[k])), med(me[k]).round(2), med(bag[k]).round(2)) for x, k in zip(xs, q)]); print("directions: r", cor(Y[same], Z[same]).round(3), "share", r2(Y[same], Z[same]).round(3), "all", cor(Y, Z).round(3), r2(Y, Z).round(3))
for x, s in ((X1, "(a) 違うネットワークの2つの層"), (X2, "(b) 深さの同じ2つの層")): p.text(x - .60, h + 0.14, s, "south west", "figlab")
p.end()
