# fig_names.py -- eight named properties in every layer of the 36 networks: the share that is read (marks) against the depth, and what samples of 64, 256 and 768 features read (lines)
from tk import *; from sampledata import *; from shapes import mark
n = [str(v) for v in z["nam|names"]]; me = z["nam|real"]; PW = [int(v) for v in z["nam|size"]]; C = z["nam|cut"]; s_ = np.arange(.05, 1.001, .05)
def line(t):
    """the mean over the networks (siblings count as one) of the layer nearest to the depth, cut to PW[t] features"""
    o = []
    for s in s_:
        v = {}
        for q in sorted(set(NET)):
            i = np.where(NET == q)[0]; i = i[np.argmin(np.abs(DEP[i] - s))]
            if np.isfinite(C[t, i, 0]): v.setdefault(SIB[i], []).append(C[t, i])
        o.append(np.mean([np.mean(a, 0) for a in v.values()], 0))
    return np.array(o)
L = [line(t) for t in range(len(PW))]
SHOW = [("look: green", "緑っぽさ"), ("look: contrast", "コントラスト"), ("look: edges lying", "輪郭の向き"), ("look: coarse texture", "粗い質感"), ("sky", "空"), ("tree", "木"), ("person", "人"), ("car", "車")]; short = [v.split(",")[0] for v in n]
p = Pic("fig_names"); w, h = 2.78, 2.05; gx, gy = 0.46, 0.80; TONE = ["navyc!30!white", "navyc!62!white", "navyc"]; bin_ = (P > 150).astype(int) + (P > 500); rng = np.random.default_rng(0); jit = rng.uniform(-.008, .008, len(DEP)); RT = ["redc!42!white", "redc!70!white", "redc"]
for i, (k, s) in enumerate(SHOW):
    j = n.index(k) if k in n else short.index(k); a, b = i % 4, i // 4; x, y = 0.80 + a * (w + gx), (1 - b) * (h + gy); A = Panel(p, x, y, w, h, (0, 1.02), (0, 1), (0, .5, 1), (0, .5, 1) if a == 0 else (), "", "層の深さ $s$" if b == 1 and a == 0 else "", "読める割合" if a == 0 else "", ygap=0.62, xfmt=lambda v: f"{v:g}" if b == 1 else "", fmt=lambda v: f"{v:g}")
    for t in range(3):
        for q in np.where(bin_ == t)[0]: mark(p, A.X(min(DEP[q] + jit[q], 1.015)), A.Y(max(me[q, j], 0)), "o" if CNN_[q] else "t", TONE[t], 0.42, fill=True)
    for t in range(len(PW)): A.line(s_, L[t][:, j], color=RT[t], width=1.1)
    p.text(x + 0.06, y + h + 0.04, s, "south west", "figlab"); print(k, [L[t][[1, 9, 19], j].round(2).tolist() for t in range(len(PW))])
    if i == 7: [p.text(A.X(1.02) + 0.06, A.Y(L[t][-1, j]), f"{pw:,}".replace(",", "\\,"), "west", color=RT[t]) for t, pw in enumerate(PW)]; p.text(A.X(1.02) + 0.06, A.Y(L[2][-1, j]) + 0.28, "個数", "west", color="redc")
p.end()
