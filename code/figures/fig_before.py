# fig_before.py -- 11 networks before and after they learn.  (a), (b) right answers for places: every layer against the sample from the other networks;  (c) right answers by depth, one line per network
from tk import *; from sampledata import *; from shapes import mark
p = Pic("fig_before"); h, w = 3.1, 3.35; X = [0.80, 5.35, 9.90]; pct = lambda v: f"{100 * v:.0f}"; k_ = [str(v) for v in z["before|layers"]]; net = np.array([v.rsplit("|", 1)[0] for v in k_]); dep = z["before|depth"]; cnn = np.array([bool(CNN_[NET == n][0]) for n in net]); ok_ = z["before|scored"]; hi = .85; tk_ = (0, .2, .4, .6, .8)
for i, (a, s) in enumerate((("before", "(a) 学習の前"), ("after", "(b) 学習の後"))):
    x, y = z[f"before|right|{a}_sample"][ok_, 0].astype(float), z[f"before|right|{a}"][ok_, 0].astype(float); A = Panel(p, X[i], 0, w, h, (0, hi), (0, hi), tk_, tk_, "", "予測した正解率 (\\%)", "測定した正解率 (\\%)" if i == 0 else "", ygap=0.62, fmt=pct); p.line([(A.X(0), A.Y(0)), (A.X(hi), A.Y(hi))], "black!70", 0.5)
    if a == "before" and "before|right|twin_sample" in z.files:
        t = z["before|right|twin_sample"][ok_, 0].astype(float); [mark(p, A.X(u), A.Y(v), "o" if c else "t", "redc!80!white", 0.55) for u, v, c in zip(t, y, cnn[ok_])]; print("twin r", cor(y, t).round(3), "share", r2(y, t).round(3)); p.text(A.X(.03), A.Y(.80), "同じ構造, 別の乱数", "west", color=RED); p.text(A.X(.03), A.Y(.70), "ほかのネットワーク", "west", color="black!55")
    for u, v, c in zip(x, y, cnn[ok_]): mark(p, A.X(u), A.Y(v), "o" if c else "t", "black!50" if a == "before" else "navyc!70!white", 0.65)
    p.text(X[i] - (0.62 if i == 0 else 0.42), h + 0.14, s, "south west", "figlab"); print(a, "layers", ok_.sum(), "r", cor(y, x).round(3), "share", r2(y, x).round(3), "bias", (100 * (x - y).mean()).round(1))
C = Panel(p, X[2], 0, w, h, (0, 1), (0, hi), (0, .5, 1), tk_, "", "層の深さ $s$", "", ygap=0.62, fmt=pct, xfmt=lambda v: f"{v:g}")
for a, c in (("before", "black!45"), ("after", BLUE)):
    for n in sorted(set(net)): q = net == n; C.line(dep[q], z[f"before|right|{a}"][q, 0], color=c, width=0.7)
p.text(C.X(.98), C.Y(.79), "学習の後", "east", color=BLUE); p.text(C.X(.98), C.Y(.36), "学習の前", "east", color="black!55"); p.text(X[2] - 0.42, h + 0.14, "(c) 11種類のネットワーク", "south west", "figlab"); p.end()
b_, a_ = z["before|right|before"][:, 0], z["before|right|after"][:, 0]; e = dep == 1; print("last block before", np.sort(100 * b_[e]).round(0), "after", np.sort(100 * a_[e]).round(0))
