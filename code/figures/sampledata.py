# sampledata.py -- the measured values (results/sample.npz, written by code/scripts/11_export.py) and the score of a prediction
import json
import numpy as np
from law import DATA
z = np.load(f"{DATA}/sample.npz", allow_pickle=True); TE = [str(v) for v in z["te"]]; NET = np.array([t.rsplit("|", 1)[0] for t in TE]); BLOCK = np.array([int(t.rsplit("|", 1)[1]) for t in TE]); DEP, P, FOLD, CNN_, SIB, BUILD, VAR = z["dep"], z["p"], z["fold"], z["cnn"], z["sib"], z["build"], z["var"]
PLACE, LOOK = [0], [1, 2, 3, 4]; ALL = DEP > 0; FIRST, SECOND, LAST = DEP <= .5, DEP > .5, DEP == 1; med = np.median
def err(name, idx):
    """sum of the squared errors of every layer over the pairs of the groupings idx (up to the number of pairs)"""
    s = z[f"sc|{name}"]; return sum((1 - s[:, 3 * i]) * VAR[:, i] for i in idx)
def skill(name, idx, q=ALL):
    """share of what differs between the layers:  1 - sum (y - prediction)^2 / sum (y - mean of the other networks)^2"""
    a, b = err(name, idx), err("mean", idx); q = q & np.isfinite(a); return 1 - a[q].sum() / b[q].sum()
def boot(name, idx, n=2000, seed=0):
    """95 % interval when the families of networks are drawn again"""
    a, b = err(name, idx), err("mean", idx); g = sorted(set(SIB)); A = np.array([a[SIB == h].sum() for h in g]); B = np.array([b[SIB == h].sum() for h in g]); r = np.random.default_rng(seed); w = r.integers(0, len(g), (n, len(g))); return np.quantile(1 - A[w].sum(1) / B[w].sum(1), [.025, .975])
def gain(a, b, idx, n=4000, seed=0):
    """95 % interval of skill(a) - skill(b) when the families of networks are drawn again"""
    g = sorted(set(SIB)); S = [np.array([e[SIB == h].sum() for h in g]) for e in (err(a, idx), err(b, idx), err("mean", idx))]; w = np.random.default_rng(seed).integers(0, len(g), (n, len(g))); A, B, M = (v[w].sum(1) for v in S); return np.quantile((B - A) / M, [.025, .975])
def gain_right(a, b, i=0, n=4000, seed=0):
    """95 % interval of the difference of the shares of right answers that are foretold (grouping i) when the families of networks are drawn again;  the difference itself"""
    y, x, w = (z[f"right|{k}"][:, i].astype(float) for k in ("real", a, b)); g = sorted(set(SIB)); ix = [np.where(SIB == h)[0] for h in g]; o = []
    for row in np.random.default_rng(seed).integers(0, len(g), (n, len(g))): q = np.concatenate([ix[j] for j in row]); o.append(r2(y[q], x[q]) - r2(y[q], w[q]))
    return *np.quantile(o, [.025, .975]), r2(y, x) - r2(y, w)
within = lambda name, idx, q=ALL: med(z[f"sc|{name}"][q][:, [3 * i for i in idx]].mean(1))
r2 = lambda y, x: 1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum(); cor = lambda y, x: np.corrcoef(y, x)[0, 1]
INFO = json.loads(str(z["info"])) if "info" in z.files else {}; SHORT = {k: v[0] for k, v in INFO.items()}; TASK = {k: v[2] for k, v in INFO.items()}            # network: short name, siblings, task, millions of pictures, blocks
