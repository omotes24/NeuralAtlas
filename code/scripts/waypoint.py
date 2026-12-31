"""The numbers of Section 6.3 and Appendix K, the waypoint law, computed again from the measured values in results/   (numpy and scipy only, about three minutes)

results/ade_new.npz, coco_new.npz   ln d' of transformers that were not used while the law was looked for (the other files: see recompute.py)
results/ade_convolution.npz         ln d' of 57 networks with convolutions, longest stage, mean of the whole image"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
from unimodal.names import AMOUNT, BIG, ELEVEN, NEW, REGIONS, TASKS
from unimodal.ratio import classifications, only, ratio
from unimodal.universal import family, half_of_pairs
from unimodal.waypoint import Common, apart, distance, foretell, law, near_level, on_way, passes, said_layers

R = f"{HERE}/../results"


def read(name):
    z = np.load(f"{R}/{name}.npz")
    return lambda k: z[k] / 5000 if z[k].dtype == np.int16 else z[k], [k for k in z.files if k != "ends"]


class Ways:
    """for the name of a network: the common way and the waypoint of the networks of other families"""

    def __init__(self, v, weight):
        x = {n: np.linspace(0, 1, q.shape[1]) for n, q in v.items()}
        self.made = {f: Common([v[n] for n in v if family(n) != f], [x[n] for n in v if family(n) != f], weight) for f in {family(n) for n in v}}
        self.all = Common(list(v.values()), list(x.values()), weight)

    def __call__(self, name):
        return self.made.get(family(name), self.all)


def compare(name, v, ways, halves):
    said = [foretell(q, ways(n), ways(n).state(DEPTH), halves) for n, q in v.items()]
    mean = {k: 100 * np.mean([s[k] for s in said]) for k in said[0]}
    fewer = {k: sum(s["law"] < s[k] for s in said) for k in ("way", "line")}
    print(f"  {name:34s} networks {len(v):3d}   waypoint law {mean['law']:.1f}   single-peak law {mean['way']:.1f}   one straight line {mean['line']:.1f}   common way moved to both ends {mean['bent']:.1f}   better than the single-peak law in {fewer['way']}, than one line in {fewer['line']}", flush=True)


(ade, _), (coco, _), (ade_new, fresh), (coco_new, fresh_coco), (other, trained), (conv, convs) = map(read, ("ade", "coco", "ade_new", "coco_new", "other_training", "ade_convolution"))
ends, e = ade("ends"), coco("ends")
(sets, weight), (_, w_) = classifications(ends), classifications(e)
halves, half_coco = half_of_pairs(ends), half_of_pairs(e)
every, seen = {n: ade(n) for n in NEW + BIG}, {n: coco(n) for n in NEW}
later, later_coco = {n: ade_new(n) for n in fresh}, {n: coco_new(n) for n in fresh_coco}
of, of_coco = Ways(every, weight), Ways(seen, w_)
pixels = {f"imagegpt-{k}": ade(f"imagegpt-{k}") for k in ("small", "medium", "large")}

print("Figure (b)   distance from the common way (per cent of d') at the relative depths 0, 0.1, ... 1")
for name, v, ways, w in (("ADE20K", every, of, weight), ("COCO", seen, of_coco, w_), ("ADE20K, new", later, of, weight), ("COCO, new", later_coco, of_coco, w_)):
    d = {n: apart(q, ways(n), w) for n, q in v.items()}
    print(f"  {name:12s} networks {len(v):3d}   " + " ".join(f"{100 * np.sqrt(x):.1f}" for x in np.mean(list(d.values()), 0)), flush=True)
    if name in ("ADE20K", "COCO"):
        least = {float(np.linspace(0, 1, 11)[np.mean([d[n] for n in d if family(n) != f], 0).argmin()]) for f in {family(n) for n in d}}
        print(f"     least at the depth {sorted(round(x, 1) for x in least)}, whichever family is left out")
        assert least == {np.linspace(0, 1, 11)[3]}
DEPTH = 0.3

print("Table   the layers between the first and the last one are foretold (error in per cent of d')")
compare("ADE20K", every, of, halves)
compare("ADE20K, new", later, of, halves)
compare("ADE20K, trained for other tasks", {n: other(n) for n in trained if n.startswith("looks|")}, of, halves)
compare("COCO", seen, of_coco, half_coco)
compare("COCO, new", later_coco, of_coco, half_coco)
compare("ImageGPT", pixels, of, halves)
compare("networks with convolutions", {n: conv(n) for n in convs}, lambda n: of.all, halves)

print("The waypoint is passed")
near = {n: passes(v, of(n).state(DEPTH), weight) for n, v in (every | later).items()}
a = np.array(list(near.values()))
print(f"  {len(a)} networks: smallest distance {100 * a[:, 0].mean():.1f} % on average, straight line between the own first and last layer {100 * a[:, 2].mean():.1f} %, nearer than this line: {(a[:, 0] < a[:, 2]).sum()};  new networks: median {100 * np.median([near[n][0] for n in later]):.1f} %")
amount, _ = read("amount")
no_clip = Common([every[n] for n in every if family(n) != "clip"], [np.linspace(0, 1, every[n].shape[1]) for n in every if family(n) != "clip"], weight)
for shown in sorted(set(AMOUNT.values())):
    v = [amount(f"looks|{n}") for n in AMOUNT if AMOUNT[n] == shown]
    print(f"  {shown / 1e6:8,.1f} million pairs: the last layer is {100 * np.mean([distance(q[:, -1], no_clip.state(DEPTH), weight) for q in v]):.1f} % away from the waypoint, the way passes it at {100 * np.mean([passes(q, no_clip.state(DEPTH), weight)[0] for q in v]):.1f} %")

print("The single peak follows:  rho of the trajectories that the three states give")
r = []
for n, v in (every | later).items():
    said, _ = said_layers(v, of(n), of(n).state(DEPTH))
    r.append(ratio(said, sets, weight, draws=12)["rho"])
print(f"  {len(r)} networks: mean {np.mean(r):.2f}, least {min(r):.2f}")
for n, v in pixels.items():
    said, forwards = said_layers(v, of.all, of.all.state(DEPTH))
    print(f"  {n:16s} rho of colour from the three states {ratio(said, sets, only(sets, 1, ends[-1]), draws=12)['rho']:.2f}, measured {ratio(v, sets, only(sets, 1, ends[-1]), draws=12)['rho']:.2f};  the layers go only forwards on the two lines: {forwards}")

print("Appendix   the waypoint at other depths, and two waypoints (error in per cent of d')")


def at_depths(v, common, depths):
    out = []
    for a_, b_ in (halves, halves[::-1]):
        out.append(on_way(v, *law(v[:, 0], [common.state(x) for x in depths], v[:, -1], weight), near_level(v.mean(0), common, a_), a_, b_)[0])
    return np.mean(out)


for depths in ((0.1,), (0.2,), (0.3,), (0.4,), (0.5,), (0.6,), (0.8,), (0.15, 0.45)):
    print(f"  {', '.join(map(str, depths)):12s} {100 * np.mean([at_depths(v, of(n), depths) for n, v in every.items()]):.1f}   new networks {100 * np.mean([at_depths(v, of(n), depths) for n, v in later.items()]):.1f}", flush=True)

print("Appendix   one task at a time (error in per cent of d'):  the waypoint is the state of the common way of the task at the depth 0.3")
(tasks, _), (regions, measured) = read("tasks"), read("regions")


def one_task(v):
    """v: {network: ln d'} for one task  ->  mean errors of the waypoint law, the single-peak law, one line, the common way moved to both ends"""
    sizes = [q.shape[2] for q in v.values()]
    pairs = max(set(sizes), key=lambda k: (sizes.count(k), k))
    v = {n: q for n, q in v.items() if q.shape[2] == pairs}
    first = np.zeros(pairs, bool)
    first[np.random.default_rng(0).permutation(pairs)[: pairs // 2]] = True
    ways = Ways(v, np.full(pairs, 1 / pairs))
    said = [foretell(q, ways(n), ways(n).state(DEPTH), (first / first.sum(), ~first / (~first).sum())) for n, q in v.items()]
    return [100 * np.mean([r[k] for r in said]) for k in ("law", "way", "line", "bent")]


for title, groups in (
    ("16 tasks of VTAB but one (one pair of classes)", {t: {n: tasks(f"pairs|{n}|{t}") for n in ELEVEN if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")} for t in TASKS if t != "pcam"}),
    ("13 tasks of small regions", {t: {n: regions(f"{t}|{n}") for n in ELEVEN if f"{t}|{n}" in measured} for t in REGIONS}),
):
    r = {t: one_task(v) for t, v in groups.items()}
    for t, q in r.items():
        print(f"     {t:32s} waypoint law {q[0]:.1f}   single-peak law {q[1]:.1f}   one line {q[2]:.1f}   common way moved to both ends {q[3]:.1f}", flush=True)
    a = np.array(list(r.values()))
    print(f"  {title}: mean {' '.join(f'{x:.1f}' for x in a.mean(0))};  the waypoint law is better than the single-peak law in {(a[:, 0] < a[:, 1]).sum()}, than one line in {(a[:, 0] < a[:, 2]).sum()} of {len(a)} tasks", flush=True)
