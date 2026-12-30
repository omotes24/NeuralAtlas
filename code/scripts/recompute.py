"""The main numbers of the paper, computed again from the measured values in results/   (numpy only, no images and no GPU, half a minute)

results/ade.npz          ln d' of 3,786 pairs of classes of ADE20K in the layers of 65 public networks [2 halves of the images, layers, pairs]
results/coco.npz         the same for 4,306 pairs of classes of COCO in 48 networks
results/trained.npz      the same for the networks that were trained for the interventions
results/tasks.npz        16 tasks of VTAB: ln d' in the layers of 11 networks (pairs), rates of right answers of linear probes (probe)
results/elevation.npz    the elevation of a toy, with and without the input embedding
results/other.json       values whose tables are too large for this repository
ade_labels.npz and coco_labels.npz hold the class of every image in the five classifications;  they are not needed here.
ln d' is stored in whole numbers of 1/5000 (in trained.npz as it is)."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
from unimodal.names import BIG, DEEP, ELEVEN, LARGE, NEW, TASKS
from unimodal.ratio import classifications, only, ratio, rebuilt, rho
from unimodal.search import fibonacci

R = f"{HERE}/../results"


def read(name):
    z = np.load(f"{R}/{name}.npz")
    return lambda k: z[k] / 5000 if z[k].dtype == np.int16 else z[k]


def line(name, v):
    v = np.array(v)
    print(f"  {name:34s} networks {len(v):3d}   mean {v.mean():.2f}  least {v.min():.2f}  most {v.max():.2f}", flush=True)


ade, coco, trained, tasks, toy, other = *map(read, ("ade", "coco", "trained", "tasks", "elevation")), json.load(open(f"{R}/other.json"))
ends = ade("ends")
sets, weight = classifications(ends)

print("Table 2   the unimodality ratio (predicted: 1)")
new = {n: ade(n) for n in NEW}
big = {n: ade(n) for n in BIG}
e, (s_, w_) = coco("ends"), classifications(coco("ends"))
line("ADE20K", [ratio(v, sets, weight, draws=60)["rho"] for v in new.values()])
line("COCO", [ratio(coco(n), s_, w_, draws=60)["rho"] for n in NEW])
line("ADE20K, 0.4 billion weights or more", [ratio(v, sets, weight, draws=60)["rho"] for v in big.values()])
r = []
for n in ELEVEN:
    v = [tasks(f"pairs|{n}|{t}") for t in TASKS if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")]  # fewer images than features: d' is not defined
    s, w = classifications(np.cumsum([0] + [x.shape[2] for x in v]))
    r.append(ratio(np.concatenate(v, 2), s, w)["rho"])
line("VTAB, 16 tasks", r)
line("  if trajectories were monotone", [ratio(v, sets, weight, "monotone", 8)["rho"] for v in new.values()])
apart = np.concatenate([rebuilt(v) for v in (*new.values(), *big.values())])
print(f"  pairs of classes of all networks: {len(apart)};  total - needed variation at most 0.1 in {100 * (apart <= 0.1).mean():.0f} %")

print("Table 3   the interventions      all  places colour texture layout outline   right answers (%): objects, colour")
for k in ("both", "cut6", "cut9", "release6", "release9", "keep6", "small6", "small9", "small6_fixed", "small9_fixed", "t_both", "t_cut6"):
    all_, alone = rho(trained(k), ends)
    right = other["right"].get(k)
    print(f"  {k:28s} {all_:5.2f}   " + "   ".join(f"{q:.2f}" for q in alone) + (f"     {100 * right[0]:.1f}  {100 * right[1]:.1f}" if right else ""), flush=True)

print("Table 4   the best layer for a new task")
same = {}
for name, networks in (("12 to 27 layers", ELEVEN), ("32 or 40 layers", DEEP), ("24 layers", LARGE)):
    try:
        A = [tasks(f"probe|{n}|{t}") for n in networks for t in TASKS]
    except KeyError:
        continue
    seen = [fibonacci(lambda l: a[l, 0], len(a)) for a in A]
    chosen = {
        "last layer": [len(a) - 1 for a in A],
        "evenly spaced, as many": [max(sorted(set(np.round(np.linspace(0, len(a) - 1, len(s))).astype(int))), key=lambda l: a[l, 0]) for a, s in zip(A, seen)],
        "Fibonacci search": [max(sorted(s), key=s.get) for s in seen],
    }
    print(f"  {len(networks)} networks with {name}: the search looks at {np.mean([len(s) for s in seen]):.1f} of {np.mean([len(a) for a in A]):.1f} layers")
    for k, c in chosen.items():
        v = 100 * np.array([a[a[:, 0].argmax(), 1] - a[l, 1] for a, l in zip(A, c)])
        same.setdefault(k, []).extend(a[:, 0].argmax() == l for a, l in zip(A, c))
        print(f"    {k:24s} loses {v.mean():5.2f} points on average, {v.max():4.1f} at most;  at most one point in {100 * (v <= 1 + 1e-6).mean():.0f} %")
print("  the layer that all layers would choose:  " + ",  ".join(f"{k} {100 * np.mean(v):.0f} %" for k, v in same.items()) + f"   ({len(same['last layer'])} cases)")

print("Section 7   where it does not hold")
for size in ("small", "medium", "large"):
    print(f"  ImageGPT {size:8s} rho of colour {ratio(ade(f'imagegpt-{size}'), sets, only(sets, 1, ends[-1]), draws=6)['rho']:.2f}")
for k, text in (("whole", "elevation"), ("written", "elevation, without the input embedding")):
    v = [toy(f"elevation|{n}|{k}") for n in ELEVEN]
    line(text, [ratio(x, [slice(0, x.shape[2])], np.full(x.shape[2], 1 / x.shape[2]), draws=24)["rho"] for x in v])
c = np.array([v["quarters"] for v in other["convolution"].values() if v["group"] == "main"])
print(f"  {len(c)} networks with convolutions: median {np.median(c):.2f}, {(abs(c - 1) <= 0.05).sum()} between 0.95 and 1.05, least {c.min():.2f}")
