# fig_test.py -- (a) four blocks of DINOv2-B, all pairs, foretold by samples of the features of other networks and measured;  (b), (c) share of what differs between the layers that is foretold, by depth, for places and looks
from tk import *; from sampledata import *; from dots import dots, place as put, HNAVY
p = Pic("fig_test"); w = 2.75; gap = 0.44; X0, Ya = 0.80, 3.95; lo, hi = np.log(1.6), np.log(90); tk = [np.log(v) for v in (2, 10, 50)]; tv = lambda t: f"{np.exp(t):.0f}"; bl = [2, 5, 8, 11]
for i, l in enumerate(bl):
    x = X0 + i * (w + gap); a = Panel(p, x, Ya, w, w, (lo, hi), (lo, hi), tk, tk if i == 0 else (), "", "標本の $d'$" if i == 0 else "", "測定した $d'$" if i == 0 else "", fmt=tv, ygap=0.56); G = []
    if f"ex|sample|kinds|{l}" in z.files:
        for c, col, op, r in (("kinds", HNAVY, .10, .28), ("colour", "#C0392B", .35, .42)): G.append((z[f"ex|sample|{c}|{l}"].astype(float), z[f"ex|seen|{c}|{l}"].astype(float), col, r, op))
        dots(f"test_{i}", w, w, (lo, hi), (lo, hi), G); put(p, f"test_{i}", x, Ya, w, w)
    p.line([(a.X(lo), a.Y(lo)), (a.X(hi), a.Y(hi))], "black!70", 0.5); p.text(x + 0.06, Ya + w - 0.02, f"ブロック {l + 1}", "north west")
    if i == 0: p.dot(x + 1.72, Ya + 0.46, RED, 1.3); p.text(x + 1.80, Ya + 0.46, "色の群", "west"); p.dot(x + 1.72, Ya + 0.18, BLUE, 1.3); p.text(x + 1.80, Ya + 0.18, "場所", "west")
h, W2 = 2.55, 5.1; B = np.linspace(0, 1, 9); mid = (B[1:] + B[:-1]) / 2; S_ = [("reg", "回帰", "black!60", "densely dashed", 0.8), ("same", "同じ深さの平均", "black!60", "", 0.8), ("sample", "標本", RED, "", 1.2)]
for k, (x, idx, s) in enumerate(((X0, PLACE, "(b) 場所の種類"), (X0 + W2 + 1.10, LOOK, "(c) 見た目で分けた群"))):
    A = Panel(p, x, 0, W2, h, (0, 1), (-.25, 1), (0, .5, 1), (0, .5, 1), "", "層の深さ $s$", "予測が当てた割合" if k == 0 else "", ygap=0.62); p.line([(x, A.Y(0)), (x + W2, A.Y(0))], "black!35", 0.3); ends = []
    for n, t, c, st, lw in S_: v = np.array([skill(n, idx, (DEP > a) & (DEP <= b)) for a, b in zip(B, B[1:])]); A.line(mid, np.maximum(v, -.25), color=c, width=lw, style=st); A.dots(mid, np.maximum(v, -.25), color=c, r=0.9); ends.append([A.Y(max(v[-1], -.25)), t, c]); print(s, n, v.round(2))
    ends.sort(key=lambda e: -e[0]); ys = [e[0] for e in ends]
    for _ in range(300):
        for i in range(1, len(ys)):
            g = 0.27 - (ys[i - 1] - ys[i])
            if g > 0: ys[i - 1] += g / 2; ys[i] -= g / 2
    if k == 1: [p.text(A.X(mid[-1]) + 0.12, y, t, "west", color=c) for y, (_, t, c) in zip(ys, ends)]
    p.text(x - 0.62, h + 0.14, s, "south west", "figlab")
p.text(X0 - 0.62, Ya + w + 0.14, "(a) 一度も見ていないネットワーク DINOv2 (B)", "south west", "figlab"); p.end()
