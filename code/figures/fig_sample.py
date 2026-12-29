# fig_sample.py -- Figure 1.  (a) the population at three depths (marks: kinds of features, in the measured proportions) and the layers of a narrow and of a wide network as samples of it;  (b) right answers for places, foretold by samples and measured
from tk import *; from sampledata import *; from shapes import mark
KIND = [("色", "o", "redc"), ("質感", "d", "redc!62!black"), ("配置", "s", "black!42"), ("輪郭", "x", "black!78"), ("もの", "t", "navyc")]
def kind(n):
    if not n.startswith("look"): return 4
    n = n[6:]; return 0 if n in ("brightness", "red", "green", "blue", "colourfulness") else 1 if n in ("contrast", "fine texture", "coarse texture", "fine against coarse") else 3 if n.startswith("direction") or n in ("edges lying", "edges slanted") else 2
S3 = [("浅い層", (0, .15)), ("中ほどの層", (.4, .6)), ("深い層", (.9, 1.01))]
if "nam|best" in z.files:
    kd = np.array([kind(str(n)) for n in z["nam|names"]]); bs = z["nam|best"].astype(float); fr = np.stack([bs[:, kd == k].sum(1) for k in range(5)], 1); fr /= fr.sum(1, keepdims=True); SH = []
    for _, (a, b) in S3: q = (DEP > a) & (DEP <= b); fam = np.array([np.mean([fr[q & (NET == n)].mean(0) for n in sorted(set(NET[q & (SIB == g)]))], 0) for g in sorted(set(SIB[q]))]); SH.append(fam.mean(0))
    print("kinds by depth", np.round(SH, 2).tolist())
else: SH = [[.3, .2, .2, .2, .1], [.12, .2, .2, .18, .3], [.05, .08, .1, .07, .7]]; print("DRAFT: no measured proportions yet")
g = np.random.default_rng(4)
def crowd(n, sh, w, h, gap):
    """n points apart from each other in an ellipse (w, h > 0) with kinds in the proportions sh"""
    P_ = []
    for _ in range(200000):
        x, y = g.uniform(-w / 2, w / 2), g.uniform(-h / 2, h / 2)
        if (2 * x / w) ** 2 + (2 * y / h) ** 2 < .84 and all((x - a) ** 2 + (y - b) ** 2 > gap ** 2 for a, b in P_): P_.append((x, y))
        if len(P_) == n: break
    c = np.floor(np.array(sh) * len(P_)).astype(int); rest = np.array(sh) * len(P_) - c
    for i in np.argsort(-rest)[:len(P_) - c.sum()]: c[i] += 1
    k = np.repeat(range(5), c); g.shuffle(k); return P_, k
def draw_marks(p, pts, k, cx, cy, s): [mark(p, cx + x, cy + y, KIND[i][1], KIND[i][2], s) for (x, y), i in zip(pts, k)]
p = Pic("fig_sample"); X = [2.45, 5.05, 7.65]; W, H = 2.30, 1.62; Yp, Yw, Yn = 3.42, 1.55, 0.42; N = 78; big, small = 24, 8
for (name, _), sh, cx in zip(S3, SH, X):
    pts, k = crowd(N, sh, W, H, .148); p.add(f"\\draw[black!45, line width=0.6pt, fill=black!3] ({cx:.3f},{Yp:.3f}) ellipse ({W / 2:.3f} and {H / 2:.3f});"); draw_marks(p, pts, k, cx, Yp, .80); p.text(cx, Yp + H / 2 + 0.12, name, "south", "figlab")
    i = g.permutation(len(k)); a, b = i[:big], i[big:big + small]
    for m, (cy, cols, rows) in ((a, (Yw, 8, 3)), (b, (Yn, 4, 2))):
        bw, bh = cols * .165 + .10, rows * .165 + .10; p.add(f"\\draw[black, line width=0.5pt, fill=white] ({cx - bw / 2:.3f},{cy - bh / 2:.3f}) rectangle ({cx + bw / 2:.3f},{cy + bh / 2:.3f});"); o = sorted(m, key=lambda j: k[j]); g.shuffle(o)
        draw_marks(p, [((c - (cols - 1) / 2) * .165, ((rows - 1) / 2 - r) * .165) for r in range(rows) for c in range(cols)], [k[j] for j in o], cx, cy, .80)
    p.arrow((cx, Yp - H / 2 - 0.03), (cx, Yw + .33), "black", 0.7)
    p.add(f"\\draw[-{{Stealth[length=1.5mm]}}, black, line width=0.7pt] ({cx - .92:.3f},{Yp - H / 2 + .22:.3f}) .. controls ({cx - 1.06:.3f},{Yw:.3f}) and ({cx - 1.0:.3f},{Yn:.3f}) .. ({cx - .41:.3f},{Yn:.3f});")
for cy, bw in ((Yw, 8 * .165 + .10), (Yn, 4 * .165 + .10)):
    for a, b in zip(X, X[1:]): p.arrow((a + bw / 2 + .04, cy), (b - bw / 2 - .04, cy), "black!55", 0.5)
p.text(0.42, Yp, "\\shortstack[l]{母集団\\\\[-0.3mm]$F_s$}", "center"); p.text(0.62, Yw, "\\shortstack[l]{幅の広い\\\\[-0.3mm]ネットワーク}", "center"); p.text(0.62, Yn, "\\shortstack[l]{幅の狭い\\\\[-0.3mm]ネットワーク}", "center"); p.text(X[0] + .08, (Yp - H / 2 + Yw + .33) / 2, "無作為に選ぶ", "west")
x = 1.62
for t, m, c in KIND: mark(p, x, -0.30, m, c, 1.0); p.text(x + .11, -0.30, t, "west"); x += .32 + .30 * len(t) + .28
x0, y0, w = 10.35, 0.42, 3.35; hi = .88; A, B = z["right|real"][:, 0], z["right|sample"][:, 0]; pct = lambda v: f"{100 * v:.0f}"; q = Panel(p, x0, y0, w, w, (0, hi), (0, hi), (0, .2, .4, .6, .8), (0, .2, .4, .6, .8), "", "標本の正解率 (\\%)", "測定した正解率 (\\%)", ygap=0.62, fmt=pct); p.line([(q.X(0), q.Y(0)), (q.X(hi), q.Y(hi))], "black!70", 0.5)
for a, b, c in zip(B, A, CNN_): mark(p, q.X(a), q.Y(b), "o" if c else "t", "navyc!75!white", 0.60)
p.text(q.X(.03), q.Y(.83), f"相関係数 {cor(A, B):.2f}", "west"); mark(p, q.X(.50), q.Y(.17), "o", "navyc", .8); p.text(q.X(.50) + .10, q.Y(.17), "CNN", "west"); mark(p, q.X(.50), q.Y(.08), "t", "navyc", .8); p.text(q.X(.50) + .10, q.Y(.08), "それ以外", "west")
p.text(0.0, Yp + H / 2 + .50, "(a) 層は, 深さごとの母集団からの標本である", "south west", "figlab"); p.text(x0 - 0.62, Yp + H / 2 + .50, "(b) 一度も見ていないネットワーク", "south west", "figlab"); p.end()
