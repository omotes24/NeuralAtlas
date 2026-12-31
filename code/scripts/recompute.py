"""The main numbers of the paper, computed again from the measured values in results/   (numpy and scipy only, no images and no GPU, about three minutes)

results/ade.npz             ln d' of 3,786 pairs of classes of ADE20K in the layers of public networks [2 halves of the images, layers, pairs]
results/ade_other.npz       the same for the networks of the small regions that are not among the 61
results/coco.npz            the same for 4,306 pairs of classes of COCO in 48 networks
results/regions.npz         ln d' of small regions: 13 tasks in 11 networks (<task>|<network>);  track_grey: the videos without their colours;  regions_all.json: rho of the tasks in all transformers
results/heads.npz           scores by layer (all images, two halves) of heads on the frozen tokens: detection (AP, AP50), segmentation (mIoU)
results/other_training.npz  networks that were trained for other tasks: looks (as ade.npz), names (segmentation)
results/two_ends.npz        both ends of the common way, calculated from images and names for 192 ... 4,096 features (start|768, end|768);  dealt|768: the end when the names are dealt out at random
results/questions.npz       networks that saw the same images and were asked different questions [2 halves, 8 blocks, pairs];  questions_transformer.npz: the same with a transformer [2, 12, pairs], after 10, 50 and 100 % of the training
results/trained.npz         the networks that were trained for the interventions
results/tasks.npz           16 tasks of VTAB: ln d' in the layers of 11 networks (pairs), rates of right answers of linear probes (probe)
results/speed.npz           milliseconds for one image when only the first 1, 2, ... blocks of a network are kept
results/elevation.npz       the elevation of a toy, with and without the input embedding
results/other.json          values whose tables are too large for this repository
ade_labels.npz, coco_labels.npz and region_classes.npz hold the classes of the images and of the small regions;  they are not needed here.
ln d' is stored in whole numbers of 1/5000 (in trained.npz as it is)."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
from unimodal.names import BIG, BLOCKS, DEEP, ELEVEN, LARGE, LATER, NEW, OTHER, REGIONS, TASKS
from unimodal.ratio import classifications, only, ratio, rebuilt, rho
from unimodal.reach import by_chance, lost, span
from unimodal.reason import cosine, direction, foretell_by_layer, line_through, unshared, way_between
from unimodal.stopping import stop
from unimodal.universal import DEPTHS, Way, back, depth, error, family, half_of_pairs, read_at, ways

R = f"{HERE}/../results"


def read(name):
    z = np.load(f"{R}/{name}.npz")
    return lambda k: z[k] / 5000 if z[k].dtype == np.int16 else z[k], z.files


def line(name, v):
    v = np.array(v)
    print(f"  {name:44s} networks {len(v):3d}   mean {v.mean():.2f}  least {v.min():.2f}  most {v.max():.2f}", flush=True)


def one_task(v, draws=24):
    return ratio(v, [slice(0, v.shape[2])], np.full(v.shape[2], 1 / v.shape[2]), draws=draws)["rho"]


(ade, _), (coco, _), (trained, _), (tasks, _), (toy, _) = map(read, ("ade", "coco", "trained", "tasks", "elevation"))
other = json.load(open(f"{R}/other.json"))
ends = ade("ends")
sets, weight = classifications(ends)
new, big = {n: ade(n) for n in NEW}, {n: ade(n) for n in BIG}
every = new | big
depths = {n: depth(BLOCKS.get(n, v.shape[1])) for n, v in every.items()}

print("Table 2   the common way: pairs that were not used are foretold (error in per cent of d')")
way, halves = ways(every, depths, weight), half_of_pairs(ends)


def show(name, v, x, of, halves):
    said = [of(n).foretell(v[n], x[n], halves) for n in v]
    steps = [back(of(n).locate(v[n].mean(0))[1]) for n in v]
    print(f"  {name:44s} networks {len(v):3d}   " + "  ".join(f"{k} {100 * np.mean([s[k] for s in said]):.1f}" for k in ("law", "depth", "level", "noise")) + f"   largest step back {max(steps):.3f}", flush=True)


show("ADE20K", every, depths, way, halves)
seen, (e, (s_, w_)) = {n: coco(n) for n in NEW}, (coco("ends"), classifications(coco("ends")))
of_coco = ways(seen, depths, w_)
show("COCO", seen, depths, of_coco, half_of_pairs(e))
moved = []
for n in NEW:  # the places that ADE20K gives, for the pairs of COCO
    points = of_coco(n).at(way(n).locate(every[n].mean(0))[1])
    moved.append(error(seen[n], ((seen[n].mean(0) - points) @ w_).mean() + points, w_))
print(f"  COCO, with the places from ADE20K: {100 * np.mean(moved):.1f}")
more, names = read("ade_other")
more = {n: more(n) for n in names if n != "ends"}
show("ADE20K, other networks", more, {n: np.linspace(0, 1, v.shape[1]) for n, v in more.items()}, way, halves)
curves = np.stack([np.mean([(lambda r: r - (r @ weight).mean())(read_at(v[h], depths[n], DEPTHS)) for n, v in every.items()], 0) for h in (0, 1)])
print(f"  the way itself: rho {ratio(curves, sets, weight, draws=60)['rho']:.2f};  total - needed variation at most 0.02 for {100 * (rebuilt(curves) <= 0.02).mean():.1f} % of the pairs")

print("Table 3   the unimodality ratio (predicted: 1)")
line("ADE20K", [ratio(v, sets, weight, draws=60)["rho"] for v in new.values()])
line("COCO", [ratio(v, s_, w_, draws=60)["rho"] for v in seen.values()])
line("ADE20K, 0.4 billion weights or more", [ratio(v, sets, weight, draws=60)["rho"] for v in big.values()])
r = []
for n in ELEVEN:
    v = [tasks(f"pairs|{n}|{t}") for t in TASKS if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")]  # fewer images than features: d' is not defined
    s, w = classifications(np.cumsum([0] + [x.shape[2] for x in v]))
    r.append(ratio(np.concatenate(v, 2), s, w)["rho"])
line("VTAB, 16 tasks", r)
line("  if trajectories were monotone", [ratio(v, sets, weight, "monotone", 8)["rho"] for v in new.values()])
apart = np.concatenate([rebuilt(v) for v in every.values()])
print(f"  pairs of classes of all networks: {len(apart)};  total - needed variation at most 0.1 in {100 * (apart <= 0.1).mean():.0f} %")

print("Table 4   tasks of small regions: rho, and the error (%) when the way of the task is read at the relative depth or at the place that the layer has in whole pictures")
regions, measured = read("regions")
place = {n: way(n).locate((every | more)[n].mean(0))[1] for n in ELEVEN}
for t, text in REGIONS.items():
    v = {n: regions(f"{t}|{n}") for n in ELEVEN if f"{t}|{n}" in measured}
    pairs = max(x.shape[2] for x in v.values()) if t != "track" else 0
    if pairs:
        x, w = {n: depth(BLOCKS.get(n, 12)) for n in v}, np.full(pairs, 1 / pairs)
        of, missed = ways(v, x, w), []
        for n, q in v.items():
            missed.append([error(q, (q.mean(0) - p).mean() + p, w) for p in (of(n).at(x[n]), of(n).at(place[n]))])
    r = np.array([one_task(q) for q in v.values()])
    print(f"  {text:26s} rho mean {r.mean():.2f}  least {r.min():.2f}  within 0.05: {(abs(r - 1) <= 0.05).sum()}/{len(r)}" + ("   depth {:.1f}  place {:.1f}".format(*100 * np.mean(missed, 0)) if pairs else ""), flush=True)

print("Table 5   the best layer between the first and the last peak of the abilities")
cases = [(tasks(f"pairs|{n}|{t}").mean(0), 100 * tasks(f"probe|{n}|{t}")[:, 1]) for n in ELEVEN for t in TASKS if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")]
heads, names = read("heads")


def reach(name, spans, limit):
    share = np.mean([(b - a + 1) / len(s) for s, a, b in spans])
    print(f"  {name:44s} cases {len(spans):3d}   length {100 * share:.0f} %   best layer inside {100 * np.mean([lost(*q) <= limit for q in spans]):.0f} %   at random {100 * np.mean([by_chance(*q, limit) for q in spans]):.0f} %", flush=True)


reach("16 tasks of VTAB, all pairs", [(s, *span(v)) for v, s in cases], 1)
reach("16 tasks of VTAB, 90 % of the pairs", [(s, *span(v, 0.9)) for v, s in cases], 1)
top = lambda t, n: int(regions(f"{t}|{n}").mean((0, 2)).argmax())
found = [(100 * heads(f"detection|{n}")[:, 0, 0], *sorted((top("box", n), top("kind", n)))) for n in ELEVEN if f"detection|{n}" in names]
reach("detection: box and kind", found, 0.3)
reach("segmentation, 90 % of the pairs of names", [(100 * heads(f"segmentation|{n}")[:, 0], *span(regions(f"names|{n}").mean(0), 0.9)) for n in ELEVEN if f"segmentation|{n}" in names], 0.3)
ap = [100 * heads(f"detection|{n}")[:, :, 0] for n in ELEVEN if f"detection|{n}" in names]
print(f"  detection: AP of the last layer {np.mean([a[-1, 0] for a in ap]):.1f};  the best layer of one half of the images, scored on the other half: +{np.mean([[a[a[:, i].argmax(), j] - a[-1, j] for i, j in ((1, 2), (2, 1))] for a in ap]):.1f}")

at = {n: depth(BLOCKS.get(n, 12)) for n in ELEVEN if f"detection|{n}" in names}
best = {n: at[n][a[:, 0].argmax()] for n, a in zip(at, ap)}
more = []
for n, a in zip(at, ap):
    layer = abs(at[n] - np.mean([best[m] for m in at if family(m) != family(n)])).argmin()
    more.append((a[layer, 0] - a[-1, 0], at[n][layer]))
print(f"  detection: the layer is foretold from the relative depth of the best layer in networks of other families: +{np.mean([m for m, _ in more]):.1f} on average, better than the last layer in {sum(m > 0 for m, _ in more)} of {len(more)} networks")

print("Section 6   why the way is common")
whole = Way(list(every.values()), list(depths.values()), weight)


def by_layer(name, v, of, weight, halves):
    lines = {f: line_through([v[m] for m in v if family(m) != f], weight) for f in {family(n) for n in v}}
    said = [foretell_by_layer(q, unshared(of(n).curve, weight), lines[family(n)], halves) for n, q in v.items()]
    print(f"  {name}: a shared quantity for every layer, and a place on   the common way {100 * np.mean([r['curve'] for r in said]):.1f},  the straight line {100 * np.mean([r['line'] for r in said]):.1f},  no place {100 * np.mean([r['level'] for r in said]):.1f}", flush=True)


by_layer("ADE20K", every, way, weight, halves)
by_layer("COCO  ", seen, of_coco, w_, half_of_pairs(e))
middle = unshared(whole.values, weight)
size = np.linalg.svd((middle - middle.mean(0)) * np.sqrt(weight), compute_uv=False) ** 2
along = direction(whole.values, weight)
bend = []
for v in every.values():  # the shared quantity against the place on the straight line between the two ends of the common way
    m = v.mean(0)
    bend.append(np.polyfit((unshared(m, weight) - middle[0]) @ (weight * along) / ((along**2) @ weight), m @ weight, 2)[0])
print(f"  without the shared quantity {100 * size[0] / size.sum():.1f} % of the change lies on one line;  the shared quantity is concave in {sum(b < 0 for b in bend)} of {len(bend)} networks")
features, level = np.array([other["features"][n] for n in every]), np.array([way(n).locate(v.mean(0))[0] for n, v in every.items()])
groups = [level[features == p] for p in np.unique(features) if (features == p).sum() > 1]
print(f"  level: standard deviation among networks with the same number of features {np.sqrt(sum(((g - g.mean()) ** 2).sum() for g in groups) / sum(len(g) - 1 for g in groups)):.3f};  range of all {np.ptp(level):.2f}")
said, _ = read("two_ends")
start, end, dealt = said("start|768"), said("end|768"), said("dealt|768")
print("  two ends from images and names;  correlation with the ends of the common way   start " + " ".join(f"{np.corrcoef(start[s], whole.values[0][s])[0, 1]:.2f}" for s in sets) + "   end " + " ".join(f"{np.corrcoef(end[s], whole.values[-1][s])[0, 1]:.2f}" for s in sets))
for text, (a, b, shared) in {"calculated way": (start, end, True), "without the shared quantity": (start, end, False), "names dealt out at random": (start, dealt, True)}.items():
    given = Way.given(way_between(a, b, weight, shared), weight)
    missed, steps = [], []
    for v in every.values():
        for x, y in (halves, halves[::-1]):
            level_, _, points = given.locate(v.mean(0), x)
            missed.append(error(v, level_ + points, y))
        steps.append(back(given.locate(v.mean(0))[1]))
    print(f"  {text:28s} error {100 * np.mean(missed):.1f}   {sum(s <= 0.01 for s in steps)} of {len(steps)} networks go only forwards", flush=True)
told = np.array([(way_between(said(f"start|{p}"), said(f"end|{p}"), weight) @ weight).mean() for p in features])
print(f"  the level, calculated from images, names and the number of features: off by {abs(level - told).mean():.2f} on average, {abs(level - told).max():.2f} at most")
own = [cosine(direction(v.mean(0), weight), along, weight) for v in every.values()]
print(f"  direction of the public networks and of the common way: cosine {np.mean(own):.2f} on average, {min(own):.2f} at least")
asked, names = read("questions")
turned = {k: cosine(direction(asked(k).mean(0), weight), along, weight) for k in names if k != "ends"}
print("  the question alone is changed (cosine):  " + "  ".join(f"{k} {c:.2f}" for k, c in sorted(turned.items(), key=lambda q: -q[1])))
asked, names = read("questions_transformer")
print("  the same with a transformer:  " + "  ".join(f"{k} {cosine(direction(asked(k).mean(0), weight), along, weight):.2f}" for k in ("names", "pairs", "near", "colour")) + "   names after 10 % and 50 % of the training: " + "  ".join(f"{cosine(direction(asked(f'names|{q}').mean(0), weight), along, weight):.2f}" for q in ("0.1", "0.5")))
swapped = [np.mean(r["exchange"]) / np.mean((np.array(r["left_out"])[1:] + np.array(r["left_out"])[:-1]) / 2) for r in other["exchange"].values()]
print(f"  neighbouring blocks change places: {min(swapped):.1f} to {max(swapped):.1f} times the change when one block is left out ({len(swapped)} networks)")

print("Table 6   the interventions      back     all  places colour texture layout outline   right answers (%): objects, colour")
for k in ("both", "cut6", "cut9", "release6", "release9", "keep6", "small6", "small9", "small6_fixed", "small9_fixed", "t_both", "t_cut6"):
    all_, alone = rho(trained(k), ends)
    right = other["right"].get(k)
    print(f"  {k:28s} {back(whole.locate(trained(k).mean(0))[1]):6.2f}   {all_:5.2f}   " + "   ".join(f"{q:.2f}" for q in alone) + (f"     {100 * right[0]:.1f}  {100 * right[1]:.1f}" if right else ""), flush=True)

print("Table 7   the search for the best layer stops at the first significant decline")
kept_time = {n: v / v[-1] for n, v in np.load(f"{R}/speed.npz").items()}
images = {t: int(tasks(f"images|{t}")[0]) for t in TASKS}
first = ELEVEN + DEEP + LARGE  # the layer is also foretold from the best layers of these networks, as far as they are of another family
deep = {(n, t): (lambda a: a[:, 0].argmax() / (len(a) - 1))(tasks(f"probe|{n}|{t}")) for n in first for t in TASKS}
for text, networks in (("11 networks, on which the test was chosen", ELEVEN), ("12 networks of 24 to 40 layers", DEEP + LARGE), ("12 networks of other families", LATER), ("all", first + LATER)):
    rows, told = [], []
    for n in networks:
        for t in TASKS:
            a = tasks(f"probe|{n}|{t}")  # [layers, 2]: leave-one-out on the training images, test images
            chosen, computed = stop(a[:, 0], images[t])
            best = int(a[:, 0].argmax()) + 1
            rows.append((a[-1, 1], a[chosen - 1, 1], a[best - 1, 1], computed / len(a), chosen / len(a), kept_time[n][chosen - 1], chosen == best))
            layer = int(round(np.mean([deep[m, t] for m in first if family(m) != family(n)]) * (len(a) - 1)))
            told.append((a[layer, 1], (layer + 1) / len(a), kept_time[n][layer]))
    last, rate, full, computed, kept, seconds, same = 100 * np.mean(np.array(rows, float), 0)
    print(f"  {text:42s} right answers: last layer {last:.1f} %, stop {rate:.1f} %, all layers looked at {full:.1f} %;  computed {computed:.0f} %, kept {kept:.0f} % of the layers, {seconds:.0f} % of the time;  the same layer as all layers in {same:.0f} % of {len(rows)} cases")
    rate, kept, seconds = 100 * np.mean(told, 0)
    print(f"  {'':42s} no layer evaluated, the layer foretold from other networks: {rate:.1f} %, kept {kept:.0f} % of the layers, {seconds:.0f} % of the time")

print("Section 8   exceptions")
for size in ("small", "medium", "large"):
    v = ade(f"imagegpt-{size}")
    print(f"  ImageGPT {size:8s} back {back(whole.locate(v.mean(0))[1]):.2f}   rho of colour {ratio(v, sets, only(sets, 1, ends[-1]), draws=6)['rho']:.2f}")
for k, text in (("whole", "elevation"), ("written", "elevation, without the input embedding")):
    line(text, [one_task(toy(f"elevation|{n}|{k}")) for n in ELEVEN])
grey = [n for n in ELEVEN if f"track_grey|{n}" in measured and f"track|{n}" in measured]
line("tracking", [one_task(regions(f"track|{n}"), 16) for n in grey])
line("tracking, frames without colours", [one_task(regions(f"track_grey|{n}"), 16) for n in grey])
for t in ("depth", "normal"):
    line(f"{REGIONS[t]}, without the last block", [one_task(regions(f"{t}|{n}")[:, :-1]) for n in ELEVEN])
c = np.array([v["quarters"] for v in other["convolution"].values() if v["group"] == "main"])
print(f"  {len(c)} networks with convolutions: median {np.median(c):.2f}, {(abs(c - 1) <= 0.05).sum()} between 0.95 and 1.05, least {c.min():.2f}")

print("Table 11   tasks of small regions in all transformers: rho as it was measured (results/regions_all.json)")
for t, r in json.load(open(f"{R}/regions_all.json")).items():
    both = [[v for n, v in r.items() if ("mixer" in n or "resmlp" in n) == q] for q in (False, True)]
    print(f"  {REGIONS[t]:26s}" + "".join(f" {text}: {len(v):2d} networks, mean {np.mean(v):.2f}, least {min(v):.2f}, within 0.05 {100 * np.mean(abs(np.array(v) - 1) <= 0.05):3.0f} %   " for text, v in zip(("attention", "MLP"), both) if v))

print("Table 12   transformers that were trained for other tasks: rho of the five classifications, rho of segmentation, step back")
looks, names = read("other_training")
for n, task in OTHER.items():
    if f"looks|{n}" in names:
        print(f"  {task:13s} {n:46s} {rho(looks(f'looks|{n}'), ends, draws=60)[0]:.2f}  {one_task(looks(f'names|{n}'), 16):.2f}  {back(whole.locate(looks(f'looks|{n}').mean(0))[1]):.3f}", flush=True)
