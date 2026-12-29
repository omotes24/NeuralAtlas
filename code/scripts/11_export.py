"""Everything that the figures, the tables and the text of the paper need, in one file:   python scripts/11_export.py   -> results/sample.npz
(PICTURES=coco python scripts/11_export.py, before it:   -> tables/coco_summary.npz)

sc|<prediction>      [layers, 15]: for the kinds of places and the four looks  share of the differences between the pairs, the same with a free level, mean difference
right|<prediction>   [layers, 5]: right answers
predictions          mean, same, reg (rivals);  any (depth not looked at);  sample;  mixed, narrow:   never from a network of the same build
                     same_kin, reg_kin, sample_kin: networks of the same build are used as well, if they are in another fold;  build: only they are used
                     cnn, other, lab, nol: the sample from the networks of one kind;  same_cnn, ...: the mean at the same depth from them;  half: from layers that are at least twice as wide"""

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES, score
from layersample.networks import BUILD, CNN, FOLD, NETWORKS, SIBLINGS, others
from layersample.store import file

ENDS = score.ENDS
CHARTS = list(zip(ENDS, ENDS[1:]))
layers, depth, width, real = score.load()
name = [f"{q}|{l}" for q, l in layers]
at = {k: i for i, k in enumerate(name)}
net = [q for q, _ in layers]
fold, sib, build = (np.array([of[q] for q in net]) for of in (FOLD, SIBLINGS, BUILD))
cnn, label = np.array([q in CNN for q in net]), np.array([NETWORKS[q][2] == "label" for q in net])


def scores(table):
    out = np.full((len(real), 15), np.nan)
    for i in np.where(np.isfinite(table[:, 0]))[0]:
        for j, (a, b) in enumerate(CHARTS):
            y = real[i, a:b].astype(float)
            d = y - table[i, a:b]
            out[i, 3 * j : 3 * j + 3] = 1 - (d**2).mean() / y.var(), 1 - d.var() / y.var(), d.mean()
    return out


def full(v, some):
    out = np.full((len(real), v.shape[1]), np.nan, np.float32)
    out[[at[str(k)] for k in some]] = v
    return out


blocks = {q: len(json.load(open(f"features/{PICTURES}/{file(q)}.json"))) for q in NETWORKS}
out = {"te": np.array(name), "dep": depth, "p": width, "fold": fold, "sib": sib, "build": build, "cnn": cnn, "label": label, "var": np.array([[r[a:b].astype(float).var() for a, b in CHARTS] for r in real]), "right|real": score.load("right")[3]}
out["info"] = np.array(json.dumps({q: [*row, blocks[q]] for q, row in NETWORKS.items()}))
out["sc|mean"] = scores(score.mean_table(layers, real))
for kin, f in (("", "rivals"), ("_kin", "rivals_same_build")):
    z = np.load(f"tables/{PICTURES}_{f}.npz")
    for k, v in (("same", "same_depth"), ("reg", "regression")):
        out[f"sc|{k}{kin}"], out[f"right|{k}{kin}"] = scores(z[f"{v}|table"].astype(np.float32)), z[f"{v}|right"]
    out |= {f"sc|same_{k}": scores(z[f"{k}|table"].astype(np.float32)) for k in ("cnn", "other", "lab", "nol", "build") if f"{k}|table" in z.files}


def drawn(what, same_build):
    """samples: tables of ln d', right answers, network that each comes from, numbers of the samples of every layer, the file"""
    z = np.load(f"tables/{PICTURES}_{what}.npz")
    assert [str(k) for k in z["layers"]] == name
    source, used = [str(k).rsplit("|", 2)[0] for k in z["key"]], [[int(v) for v in str(u).split()] for u in z["used"]]
    assert all(source[v] in others(net[i], same_build) for i, u in enumerate(used) for v in u)
    return z["table"].astype(np.float32), z["right"], source, used, z


# ---- the sample;  networks of the same build used as well, or alone
tables, right, source, used, z = drawn("two_stage", False)
times = np.array([width[at[str(k).rsplit("|", 1)[0]]] / int(str(k).rsplit("|", 1)[1]) for k in z["key"]])  # width of the layer that the sample comes from / size of the sample
sample, weight = score.foretell(tables, source, used)
out["sc|sample"], out["right|sample"] = scores(sample), score.foretell(right, source, used)[0]
tables_, right_, source_, used_, _ = drawn("same_build", True)
kin, only = score.foretell(tables_, source_, used_)[0], lambda i, v: BUILD[source_[v]] == build[i]
out["sc|sample_kin"], out["right|sample_kin"] = scores(kin), score.foretell(right_, source_, used_)[0]
out["sc|build"], out["right|build"] = scores(score.foretell(tables_, source_, used_, only)[0]), score.foretell(right_, source_, used_, only)[0]
if PICTURES != "ade":
    np.savez_compressed(f"tables/{PICTURES}_summary.npz", **{k: v for k, v in out.items() if k == "var" or k.startswith(("sc|", "right|"))})
    sys.exit()
out["nam|sample"] = score.foretell(z["read"], source, used)[0]
out["sources"] = np.array([len({SIBLINGS[source[v]] for v in u}) for u in used])
out["short"] = np.array([max(int(str(z["key"][v]).rsplit("|", 1)[1]) for v in u) < p for u, p in zip(used, width)])  # no network has a layer near this depth that is wide enough
kinds = {
    "cnn": (lambda i, v: source[v] in CNN, ~cnn),
    "other": (lambda i, v: source[v] not in CNN, cnn),
    "lab": (lambda i, v: NETWORKS[source[v]][2] == "label", ~label),
    "nol": (lambda i, v: NETWORKS[source[v]][2] != "label", label),
    "half": (lambda i, v: times[v] >= 2, cnn | ~cnn),
}
left = {"raw": real[:, : ENDS[1]] - real[:, : ENDS[1]].mean(0), "left": (real - sample)[:, : ENDS[1]], "kin": (real - kin)[:, : ENDS[1]]}
for k, (keep, new) in kinds.items():
    t, r = score.foretell(tables, source, used, keep)[0], score.foretell(right, source, used, keep)[0]
    t[~new], r[~new] = np.nan, np.nan
    out[f"sc|{k}"], out[f"right|{k}"] = scores(t), r

out["cut|key"], out["cut|right"] = z["key"], right  # every sample by itself: network|block|size, right answers

# ---- only a few groups of siblings to draw from: mean squared error over 6 choices
rng = np.random.default_rng(1)
for m in (1, 2, 4, 8):
    e = np.zeros((len(real), 5))
    for _ in range(6):
        for i, u in enumerate(used):
            family = np.array([SIBLINGS[source[v]] for v in u])
            v = [int(rng.choice(np.array(u)[family == f])) for f in rng.permutation(sorted(set(family)))[:m]]
            d = (real[i] - tables[v].mean(0)) ** 2
            e[i] += [d[a:b].mean() / 6 for a, b in CHARTS]
    out[f"few|{m}"] = e

# ---- how far a new network is from the mean of the others, in distances of one of the others
far = np.full((len(real), 5), np.nan)
for i, (u, w) in enumerate(zip(used, weight)):
    w = np.array([w[v] for v in u])
    n = 1 / (w**2).sum()
    if out["sources"][i] >= 5:
        for j, (a, b) in enumerate(CHARTS):
            spread = w @ ((tables[u][:, a:b] - sample[i, a:b]) ** 2).mean(1)
            far[i, j] = (((real[i, a:b] - sample[i, a:b]) ** 2).mean() / (spread * (n + 1) / (n - 1))) ** 0.5
out["dist"] = far

# ---- the other samples
for k in ("mixed", "narrow", "any_depth"):
    f = f"tables/ade_{k}.npz"
    if os.path.exists(f):
        z = np.load(f)
        if k == "any_depth":
            t_, r_, source_, used_, _ = drawn(k, False)
            t, r = score.foretell(t_, source_, used_)[0], score.foretell(r_, source_, used_)[0]
        else:
            t, r = full(z["table"], z["layers"]), full(z["right"], z["layers"])
        out[f"sc|{k.split('_')[0]}"], out[f"right|{k.split('_')[0]}"] = scores(t), r
        if k == "mixed":
            left["mixed"] = (real - t)[:, : ENDS[1]]

# ---- what is left over: correlation of two networks that are no siblings, at the same depth, inside a fold
for k, x in left.items():
    ok = np.isfinite(x[:, 0])
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    out[f"corr|{k}"] = np.array([(x[i] @ x[j], (depth[i] + depth[j]) / 2, int(cnn[i]) + int(cnn[j]), build[i] == build[j]) for i, j in itertools.combinations(range(len(x)), 2) if fold[i] == fold[j] and sib[i] != sib[j] and abs(depth[i] - depth[j]) < 0.06 and ok[i] and ok[j]], np.float32)

# ---- named properties, pairs of layers, siblings, one network as an example
if os.path.exists("tables/ade_named.npz"):
    z = np.load("tables/ade_named.npz")
    out |= {f"nam|{k}": z[k] for k in z.files if k != "layers"}
    out["nam|real"] = score.load("read")[3]
if os.path.exists("tables/ade_alike.npz"):
    z = np.load("tables/ade_alike.npz")
    out["sim"] = np.c_[z["pairs"], [int(a.rsplit("|", 1)[0] in CNN) + int(b.rsplit("|", 1)[0] in CNN) for a, b in z["layers"]]].astype(np.float32)
if os.path.exists("tables/ade_siblings.npz"):
    z = np.load("tables/ade_siblings.npz")
    out |= {f"siblings|{k}": z[k] for k in z.files}
for l in (2, 5, 8, 11):
    i = at[f"hub:dinov2_vitb14|{l}"]
    for c, (a, b) in (("kinds", CHARTS[0]), ("colour", CHARTS[1])):
        out[f"ex|sample|{c}|{l}"], out[f"ex|seen|{c}|{l}"] = sample[i, a:b], real[i, a:b]

# ---- the networks before they learn
if os.path.exists("tables/ade_untrained.npz"):
    z = np.load("tables/ade_untrained.npz")
    out |= {f"before|{k}": z[k] for k in z.files}

# ---- other pictures
if os.path.exists("tables/coco_summary.npz"):
    z = np.load("tables/coco_summary.npz")
    out |= {f"coco|{k}": z[k] for k in z.files}
os.makedirs("results", exist_ok=True)
np.savez_compressed("results/sample.npz", **{k: v.astype(np.float32) if v.dtype == np.float64 and v.ndim > 1 else v for k, v in out.items()})
print(len(out), "arrays,", round(os.path.getsize("results/sample.npz") / 1e6, 1), "MB")
