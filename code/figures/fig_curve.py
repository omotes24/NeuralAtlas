# fig_curve.py -- the width is the size of the sample: right answers for places against the width, at three depths;  marks: the layers as they are;  red: samples of the same depth from all networks (mean over the networks, band: their standard deviation)
from tk import *; from sampledata import *; from shapes import mark
K = [str(k).rsplit("|", 2) for k in z["cut|key"]]; at = {t: i for i, t in enumerate(TE)}; kd = np.array([DEP[at[f"{a}|{b}"]] for a, b, _ in K]); kp = np.array([int(c) for _, _, c in K]); ks = np.array([SIB[at[f"{a}|{b}"]] for a, b, _ in K]); kr = z["cut|right"][:, 0]; A_ = z["right|real"][:, 0]
p = Pic("fig_curve"); w, h = 3.55, 3.0; X = [0.80 + i * (w + 0.62) for i in range(3)]; D = [("浅い層", 0, .2), ("中ほどの層", .4, .6), ("深い層", .85, 1.01)]; SZ = [16, 32, 64, 96, 128, 192, 256, 384, 512, 576, 768, 1024, 1512, 2048]
for i, (x, (t, a, b)) in enumerate(zip(X, D)):
    B = Panel(p, x, 0, w, h, (0, 2100), (0, .9), (0, 500, 1000, 1500, 2000), (0, .2, .4, .6, .8), "", "層の幅 $p$", "正解率 (\\%)" if i == 0 else "", ygap=0.62, fmt=lambda v: f"{100 * v:.0f}", xfmt=lambda v: f"{v:,}".replace(",", "\\,")); C = []
    for s in SZ:
        q = (kd > a) & (kd <= b) & (np.abs(kp - s) <= .05 * s); f = sorted(set(ks[q]))
        if len(f) >= 3: v = np.array([kr[q & (ks == g)].mean() for g in f]); C.append((kp[q].mean(), v.mean(), v.std(ddof=1), len(f)))
    C = np.array(C); up = [(B.X(u), B.Y(m + s)) for u, m, s, _ in C]; dn = [(B.X(u), B.Y(m - s)) for u, m, s, _ in C][::-1]; p.add("\\fill[redc!14!white] " + " -- ".join(f"({u:.3f},{v:.3f})" for u, v in up + dn) + " -- cycle;"); q = (DEP > a) & (DEP <= b)
    for u, v, c in zip(P[q], A_[q], CNN_[q]): mark(p, B.X(u), B.Y(v), "o" if c else "t", "navyc!80!white", 0.62)
    B.line(C[:, 0], C[:, 1], color=RED, width=1.2); p.text(x - (0.62 if i == 0 else 0.42), h + 0.14, f"({'abc'[i]}) {t}", "south west", "figlab"); print(t, q.sum(), C.round(2).tolist())
    if i == 0: B.text(1250, .34, "標本", anchor="west", color=RED); mark(p, B.X(1150), B.Y(.17), "o", "navyc", .8); B.text(1230, .17, "CNN", anchor="west"); mark(p, B.X(1150), B.Y(.08), "t", "navyc", .8); B.text(1230, .08, "それ以外", anchor="west")
p.end()
