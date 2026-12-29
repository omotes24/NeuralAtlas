# fig_self.py -- what a sample does not tell: the right answers of every network, measured minus sample with networks of the same build (mean over its blocks), against the number of pictures it has learned from
from tk import *; from sampledata import *; from shapes import mark
A_, B_ = z["right|real"], z["right|sample_kin"]; nets = sorted(set(NET)); m = np.array([np.log10(INFO[n][3] * 1e6) for n in nets]); c = np.array([CNN_[NET == n][0] for n in nets]); p = Pic("fig_self"); w, h = 5.0, 2.7; X = (0.85, 7.35); T = [6, 7, 8, 9, 10]; W = {6: "100万", 7: "1\\,000万", 8: "1億", 9: "10億", 10: "100億"}
NAME = {0: {"AIMv2-L": ("south", -.05, .09), "EVA02-B": ("west", .10, .06), "VGG16": ("west", .10, -.02), "MAE-B": ("west", .10, -.04), "DINOv2-L": ("north west", .04, -.07)}, 1: {"AIMv2-L": ("north", -.10, -.09), "R152": ("west", .10, .0), "DINOv2-L": ("south west", .04, .10), "EVA02-B": ("north west", .06, -.05)}}
for i, (x, t) in enumerate(zip(X, ("(a) 場所", "(b) 色で分けた群"))):
    d = np.array([100 * np.mean(A_[NET == n, i] - B_[NET == n, i]) for n in nets]); hi = 14; P_ = Panel(p, x, 0, w, h, (5.8, 10.3), (-hi, hi), T, (-10, 0, 10), "", "学習に使った写真の枚数", "測定 $-$ 標本 (ポイント)" if i == 0 else "", ygap=0.68, xfmt=lambda v: W[v], fmt=lambda v: f"{v:+g}".replace("-", "$-$").replace("+0", "0")); p.line([(x, P_.Y(0)), (x + w, P_.Y(0))], "black!35", 0.3); a, b = np.polyfit(m, d, 1); p.line([(P_.X(v), P_.Y(a * v + b)) for v in (6.0, 10.2)], RED, 0.9)
    for u, v, k in zip(m, d, c): mark(p, P_.X(u), P_.Y(v), "o" if k else "t", "navyc!80!white", 0.75)
    for n, (an, dx, dy) in NAME[i].items(): j = next(k for k, q in enumerate(nets) if SHORT[q] == n); p.text(P_.X(m[j]) + dx, P_.Y(d[j]) + dy, n, an, color="black!65")
    p.text(x - 0.62, h + 0.14, t, "south west", "figlab"); print(t, "r", np.corrcoef(m, d)[0, 1].round(2), "points per factor of ten", a.round(2), "range", d.min().round(1), d.max().round(1))
p.end()
