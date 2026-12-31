"""The numbers of Section 4 and Appendix H, the formula for the layers in between, computed again from the measured values in results/   (numpy and scipy only, about six minutes)

results/between.json                the groups: "origin" and "found" were used while the formula was looked for, "test 1" and "test 2" were not
results/ade_new.npz, coco_new.npz, ade_between.npz, coco_between.npz      ln d' of the transformers that are not among the 61 of Section 3.2
results/ade_convolution.npz         ln d' of 57 networks with convolutions, longest stage, mean of the whole image
results/first_layer.npz             share of the features of the first layer that is still there in every layer, without labels (scripts/25_first_layer.py)
the other files: see recompute.py"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
from unimodal.between import HALF, Common, acceleration, common_origin, depths, error, foretell, foretell_free, free, layers, measured_places, mixed, place, product, trajectories, turning_k, turns
from unimodal.names import AMOUNT, BIG, ELEVEN, NEW, REGIONS, TASKS
from unimodal.ratio import classifications
from unimodal.universal import family, half_of_pairs

R = f"{HERE}/../results"
percent = lambda x: f"{100 * np.mean(x):.1f}"


def read(name):
    z = np.load(f"{R}/{name}.npz")
    return {k: z[k] / 5000 if z[k].dtype == np.int16 else z[k] for k in z.files}


class World:
    """the transformers that were measured with one set of pictures"""

    def __init__(self, files, reference, with_way):
        self.v = {}
        for f in files:
            self.v = read(f) | self.v
        self.ends = self.v.pop("ends")
        self.sets, self.weight = classifications(self.ends)
        self.halves = half_of_pairs(self.ends)
        self.reference = {n: free(self.v[n], self.weight) for n in reference}
        self.with_way, self.origins, self.ways = with_way, {}, {}

    def origin(self, group, half=HALF):
        """the origin of the transformers of other families"""
        if (group, half) not in self.origins:
            self.origins[group, half] = common_origin([f for n, f in self.reference.items() if family(n) != group], self.weight, half)
        return self.origins[group, half]

    def way(self, group):
        """the common way of the transformers of other families"""
        if group not in self.ways:
            self.ways[group] = Common([self.v[n] for n in self.with_way if family(n) != group], self.weight)
        return self.ways[group]

    def number(self, name, v=None):
        v = self.v[name] if v is None else v
        return acceleration(free(v, self.weight), self.origin(family(name)), self.weight)


groups = json.load(open(f"{R}/between.json"))
ade = World(["ade", "ade_new", "ade_between"], groups["origin"]["ade"], NEW + BIG)
coco = World(["coco", "coco_new", "coco_between"], groups["origin"]["coco"], NEW)
amount, other = read("amount"), read("other_training")
trained = {n: v for n, v in other.items() if n.startswith("looks|")}
pairs_of_text = {n: amount[f"looks|{n}"] for n in AMOUNT}

print("Table 3   the layers between the first and the last one are foretold (error in per cent of d')")
found = {k: groups["origin"][k] + groups["found"][k] for k in ("ade", "coco")}
listed, drawn = groups["test 2, list"], groups["test 2, drawn at random"]
tables = {
    "ADE20K, found": (ade, {n: ade.v[n] for n in found["ade"]}),
    "ADE20K, test 1": (ade, {n: ade.v[n] for n in groups["test 1"]["ade"]}),
    "ADE20K, test 2, list": (ade, {n: ade.v[n] for n in listed["ade"]}),
    "ADE20K, test 2, random": (ade, {n: ade.v[n] for n in drawn["ade"]}),
    "ADE20K, other tasks": (ade, trained),
    "COCO, found": (coco, {n: coco.v[n] for n in found["coco"]}),
    "COCO, test 1": (coco, {n: coco.v[n] for n in groups["test 1"]["coco"]}),
    "COCO, test 2": (coco, {n: coco.v[n] for n in listed["coco"] + drawn["coco"]}),
}
result = {}


def line(title, r):
    mean = {k: percent([q[k] for q in r.values()]) for k in ("way", "line", "bent", "formula", "same", "places")}
    fewer = {k: sum(q["formula"] < q[k] for q in r.values()) for k in ("way", "line", "bent")}
    ks = np.percentile([q["k"] for q in r.values()], [10, 50, 90])
    print(f"  {title:24s} networks {len(r):3d}   common way {mean['way']}   own two ends {mean['line']}   whole common way through the own ends {mean['bent']}   FORMULA {mean['formula']}   k = 0.2 {mean['same']}   a place for every layer {mean['places']}   formula better than the common way in {fewer['way']}, than the own two ends in {fewer['line']}, than the whole way in {fewer['bent']}   k (10, 50, 90 %) {ks[0]:.2f} {ks[1]:.2f} {ks[2]:.2f}", flush=True)


for title, (world, v) in tables.items():
    result[title] = {n: foretell(q, world.origin(family(n)), world.way(family(n)), world.halves) for n, q in v.items()}
    line(title, result[title])
line("ADE20K, test 2", result["ADE20K, test 2, list"] | result["ADE20K, test 2, random"])
line("COCO, tests", result["COCO, test 1"] | result["COCO, test 2"])

print("Table 12   the errors without the level: k is the only number of a transformer")
tables["ADE20K, test 2"] = (ade, tables["ADE20K, test 2, list"][1] | tables["ADE20K, test 2, random"][1])
result["ADE20K, test 2"] = result["ADE20K, test 2, list"] | result["ADE20K, test 2, random"]
for title in ("ADE20K, found", "ADE20K, test 1", "ADE20K, test 2", "ADE20K, other tasks", "COCO, found", "COCO, test 1", "COCO, test 2"):
    world, v = tables[title]
    r = [foretell_free(q, world.origin(family(n)), world.way(family(n)), world.halves) for n, q in v.items()]
    mean = {k: 100 * np.mean([q[k] for q in r]) for k in r[0]}
    off = []
    for n, q in v.items():
        f, o, x = free(q, world.weight), world.origin(family(n)), depths(q)
        off.append(np.sqrt(np.mean((measured_places(f, o, world.weight) - place(x, result[title][n]["k"]))[1:-1] ** 2)))
    by_half = {h: 100 * np.mean([foretell_free(q, world.origin(family(n), h), None, world.halves, h)["formula"] for n, q in v.items()]) for h in (0.04, 0.08, 0.1, 0.12, 0.14, 0.17, 0.2, 0.3)}
    print(f"  {title:20s} networks {len(r):3d}   common way {mean['way']:.1f}   own two ends {mean['line']:.1f}   FORMULA {mean['formula']:.1f}   formula better than the common way in {sum(q['formula'] < q['way'] for q in r)}, than the own two ends in {sum(q['formula'] < q['line'] for q in r)}   place {np.mean(off):.3f}   best h {min(by_half, key=by_half.get)}", flush=True)
v = tables["ADE20K, test 2"][1]
print(f"  test 2 on ADE20K without any influence of the first layer: {100 * np.mean([foretell_free(q, ade.origin(family(n), 1e-3), None, ade.halves, 1e-3)['formula'] for n, q in v.items()]):.1f}", flush=True)

print("Table 13   the 58 transformers of test 2 (k, error of the formula, of the common way, of the line between the own two ends)")
for title in ("ADE20K, test 2, random", "ADE20K, test 2, list"):
    for n, q in sorted(result[title].items(), key=lambda q: q[1]["formula"]):
        print(f"     {n:58s} {q['k']:5.2f}   {100 * q['formula']:.1f}   {100 * q['way']:.1f}   {100 * q['line']:.1f}")

print("k belongs to the transformer")
names = [n for n in coco.v if n in ade.v and not n.startswith("imagegpt")]
every = found["ade"] + groups["test 1"]["ade"] + listed["ade"] + drawn["ade"]
ks = {n: ade.number(n) for n in every}
both = np.array([(ks[n], coco.number(n)) for n in names])
print(f"  ADE20K and COCO: {len(both)} transformers, correlation {np.corrcoef(both.T)[0, 1]:.2f}")
moved, own = [], []
for n in listed["coco"] + drawn["coco"]:
    f, o = free(coco.v[n], coco.weight), coco.origin(family(n))
    moved.append(error(f, mixed(f, o, place(depths(f), ks[n])), coco.weight))
    own.append(foretell_free(coco.v[n], o, None, coco.halves)["formula"])
print(f"  test 2 on COCO, without the level: k from COCO {percent(own)}, k from ADE20K {percent(moved)}")
tasks, regions = read("tasks"), read("regions")


def one_task(v):
    """v: {transformer: ln d'} for one task;  k comes from ADE20K   ->  errors without the level: formula, common way, k = 0.2;  with the level: formula, common way"""
    sizes = [q.shape[2] for q in v.values()]
    pairs = max(set(sizes), key=lambda k: (sizes.count(k), k))
    v = {n: q for n, q in v.items() if q.shape[2] == pairs}
    part = np.zeros(pairs, bool)
    part[np.random.default_rng(0).permutation(pairs)[: pairs // 2]] = True
    weight, halves = np.full(pairs, 1 / pairs), (part / part.sum(), ~part / (~part).sum())
    out, made = [], {}
    for n, q in v.items():
        g = family(n)
        if g not in made:
            others = [m for m in v if family(m) != g]
            made[g] = common_origin([free(v[m], weight) for m in others], weight, known=[ks[m] for m in others]), Common([v[m] for m in others], weight)
        o, way = made[g]
        f, x = free(q, weight), depths(q)
        level = np.mean([(error(q, layers(q, o, place(x, ks[n]), a)[0], b), error(q, way.layers(q, a), b)) for a, b in (halves, halves[::-1])], 0)
        out.append([error(f, mixed(f, o, place(x, ks[n])), weight), foretell_free(q, o, way, halves)["way"], error(f, mixed(f, o, place(x, 0.2)), weight), *level])
    return np.mean(out, 0)


for title, tests in (
    ("16 tasks of VTAB but one (one pair of classes)", {t: {n: tasks[f"pairs|{n}|{t}"] for n in ELEVEN if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")} for t in TASKS if t != "pcam"}),
    ("13 tasks of small regions", {t: {n: regions[f"{t}|{n}"] for n in ELEVEN if f"{t}|{n}" in regions} for t in REGIONS}),
):
    a = np.array([one_task(v) for v in tests.values()])
    m = 100 * a.mean(0)
    print(f"  {title}: k from ADE20K, without the level: formula {m[0]:.1f}, common way {m[1]:.1f}, k = 0.2 {m[2]:.1f} (formula better in {(a[:, 0] < a[:, 2]).sum()} of {len(a)});  with the level: formula {m[3]:.1f}, common way {m[4]:.1f}", flush=True)

print("k and the amount of training")
same = "CommonPool.S.image"  # the same weights as DataComp.S
clip = {n: acceleration(free(v, ade.weight), ade.origin("clip"), ade.weight) for n, v in pairs_of_text.items()}
for shown in sorted(set(AMOUNT.values())):
    q = [k for n, k in clip.items() if AMOUNT[n] == shown and same not in n]
    print(f"  {shown / 1e6:8,.1f} million pairs: k {np.mean(q):.1f} ({min(q):.2f} to {max(q):.2f})")

print("k and the value of the names in every block (scripts/23_value.py)")


def from_value(e):
    """the k of a transformer whose layers advance in proportion to the value"""
    step = np.concatenate([[0], np.cumsum(np.maximum(e, 0))])
    x = np.linspace(0, 1, len(step))
    return ((step / step[-1] - x) * x * (1 - x)).sum() / ((x * (1 - x)) ** 2).sum()


later = ("cait_xxs24", "cait_xxs36", "gmixer_24", "resmlp_36", "vit_little", "vit_wee")  # not used for the straight line
points = {n: (from_value(e[1:, 0, 0, 0]), clip[n] if n in clip else ks[n]) for n, e in read("value").items() if same not in n}
line_ = np.array([q for n, q in points.items() if not n.startswith(later)])
slope, at0 = np.polyfit(line_[:, 0], line_[:, 1], 1)
print(f"  {len(line_)} transformers: correlation {np.corrcoef(line_.T)[0, 1]:.2f}, k = {at0:.2f} + {slope:.2f} * k from the value")
gap = {n: at0 + slope * a - b for n, (a, b) in points.items() if n.startswith(later)}
print(f"  {len(gap)} others: root mean square of the difference {np.sqrt(np.mean(np.square(list(gap.values())))):.2f};  " + "  ".join(f"{n.split('.')[0]} {g:+.2f}" for n, g in gap.items()), flush=True)

print("The influence of the first layer and the share of its features that is still there")
kept = read("first_layer")


def with_share(v, origin, m, a, b):
    """the formula with the measured share m in place of 2^(-x / h)"""
    f, o, g, p, x = free(v, a), free(origin, a), free(v, b), free(origin, b), depths(v)

    def said(q, r, t):
        first = m - t * m[-1]
        return first[None, :, None] * q[:, :1] + (1 - first - t)[None, :, None] * r[:, None] + t[None, :, None] * q[:, -1:]

    steady = said(f, o, x)
    more = (said(f, o, place(x, 1)) - steady)[:, 1:-1]
    k = product((f - steady)[:, 1:-1], more, a).sum() / product(more, more, a).sum()
    return error(g, said(g, p, place(x, k)), b)


def share_origin(group, rounds=6):
    """the origin for the measured shares"""
    r = {n: f for n, f in ade.reference.items() if family(n) != group and n in kept}
    k, w = dict.fromkeys(r, 0.2), ade.weight
    for _ in range(rounds):
        above, below = 0, 0
        for n, f in r.items():
            t, m = place(depths(f), k[n]), kept[n]
            first = (m - t * m[-1])[1:-1]
            middle = 1 - first - t[1:-1]
            above = above + np.tensordot(middle, f[:, 1:-1] - first[None, :, None] * f[:, :1] - t[1:-1][None, :, None] * f[:, -1:], (0, 1)) / len(middle)
            below += (middle**2).mean()
        o = above / below
        for n, f in r.items():
            x, m = depths(f), kept[n]
            said = lambda t: (m - t * m[-1])[None, :, None] * f[:, :1] + (1 - m + t * m[-1] - t)[None, :, None] * o[:, None] + t[None, :, None] * f[:, -1:]
            more = (said(place(x, 1)) - said(x))[:, 1:-1]
            k[n] = product((f - said(x))[:, 1:-1], more, w).sum() / product(more, more, w).sum()
    return o


made = {}
for title in ("ADE20K, test 2, list", "ADE20K, test 2, random"):
    r = []
    for n, v in tables[title][1].items():
        g = family(n)
        if g not in made:
            made[g] = share_origin(g)
        r.append((np.mean([with_share(v, made[g], kept[n], a, b) for a, b in (ade.halves, ade.halves[::-1])]), foretell_free(v, ade.origin(g), None, ade.halves)["formula"]))
    r = 100 * np.mean(r, 0)
    print(f"  {title}: error without the level {r[0]:.2f} with the share, {r[1]:.2f} with 2^(-x / 0.12)", flush=True)
grid, influence, still = np.linspace(0, 1, 21), [], []
for n in every:
    if n not in kept or len(kept[n]) != ade.v[n].shape[1]:
        continue
    f, o = free(ade.v[n], ade.weight), ade.origin(family(n))
    x, a, b = depths(f), f[:, 0] - o, f[:, -1] - o
    y = f - o[:, None] - place(x, ks[n])[None, :, None] * b[:, None]
    influence.append(np.interp(grid, x, product(y, np.repeat(a[:, None], len(x), 1), ade.weight) / product(a, a, ade.weight)))
    still.append(np.interp(grid, x, kept[n]))
halved = lambda q: np.interp(-0.5, -np.median(q, 0), grid)
print(f"  {len(still)} transformers: the influence has halved at the depth {halved(influence):.2f}, the share of the features at {halved(still):.2f}")

print(f"Section 4.2, Appendix H.2   the single peak follows from the two movements:  trajectories told by the formula from the two end layers  (Proposition 1: -1 <= k <= {turning_k():.3f})")


def peaks(world, names):
    out = []
    for n in names:
        v, o = world.v[n], world.origin(family(n))
        k, w = world.number(n), world.weight
        alone, both = trajectories(v, o, k, w, shared=False)
        told, _ = trajectories(v, o, k, w)
        again = turns(told)[1]
        needed = 2 * told.max(0) - told[0] - told[-1]
        out.append((k, turns(alone)[0].max(), both @ w, (again > 0.05) @ w, (needed @ w) / ((needed + again) @ w)))
    return np.array(out)


for title, world, names in (("ADE20K", ade, every), ("COCO", coco, found["coco"] + groups["test 1"]["coco"] + listed["coco"] + drawn["coco"])):
    k, most, both, again, one_peak = peaks(world, names).T
    fits, above, below = (k >= -1) & (k <= turning_k()), k > turning_k(), k < -1
    print(f"  {title}: {len(k)} transformers, rho of the told trajectories {one_peak.mean():.3f}, least {one_peak.min():.2f};  k within the range of Proposition 1 in {fits.sum()}: at most {most[fits].max():.0f} turn;  k above it in {above.sum()}: at most {most[above].max():.0f} turns, rise again by more than 0.05 in {100 * again[above].mean():.1f} % of the pairs;  k below it in {below.sum()}: at most {most[below].max():.0f} turn")
    print(f"  {'':{len(title)}}  both ends above the origin: {100 * both.mean():.1f} % of the pairs;  the told trajectory rises again by more than 0.05: {100 * again.mean():.1f} %", flush=True)
r = [foretell(ade.v[f"imagegpt-{size}"], ade.origin(None), ade.way(None), ade.halves) for size in ("small", "medium", "large")]
print("  ImageGPT, error of the formula: " + "  ".join(f"{100 * q['formula']:.1f}" for q in r) + "   of the common way: " + "  ".join(f"{100 * q['way']:.1f}" for q in r), flush=True)

print("Limits")
conv = read("ade_convolution")
conv.pop("ends")
r = [foretell_free(v, ade.origin(None), None, ade.halves) for v in conv.values() if v.shape[1] >= 4]
print(f"  {len(r)} networks with convolutions, without the level: own two ends {percent([q['line'] for q in r])}, formula {percent([q['formula'] for q in r])}")
task = {n: tasks[f"pairs|{n}|smallnorb_label_elevation"] for n in ELEVEN}
w = np.full(next(iter(task.values())).shape[2], 1 / next(iter(task.values())).shape[2])
told = []
for n, v in task.items():
    others = [m for m in task if family(m) != family(n)]
    o = common_origin([free(task[m], w) for m in others], w, known=[ks[m] for m in others])
    said = trajectories(v, o, ks[n], w)[0]
    again, needed = turns(said)[1], 2 * said.max(0) - said[0] - said[-1]
    told.append(needed.sum() / (needed + again).sum())
print(f"  elevation: rho of the trajectories told by the formula {np.mean(told):.2f}")
