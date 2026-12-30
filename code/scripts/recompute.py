"""The main numbers of the paper, computed again from the measured values in results/   (numpy and scipy only, no images and no GPU, about three minutes)

results/ade.npz             ln d' of 3,786 pairs of classes of ADE20K in the layers of public networks [2 halves of the images, layers, pairs]
results/ade_other.npz       the same for the networks of the small regions that are not among the 61
results/coco.npz            the same for 4,306 pairs of classes of COCO in 48 networks
results/regions.npz         ln d' of small regions: 13 tasks in 11 networks (<task>|<network>);  track_grey: the videos without their colours
results/heads.npz           scores by layer (all images, two halves) of heads on the frozen tokens: detection (AP, AP50), segmentation (mIoU)
results/other_training.npz  networks that were trained for other tasks: looks (as ade.npz), names (segmentation)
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
from unimodal.names import BIG, BLOCKS, DEEP, ELEVEN, LARGE, NEW, OTHER, REGIONS, TASKS
from unimodal.ratio import classifications, only, ratio, rebuilt, rho
from unimodal.reach import by_chance, lost, span
from unimodal.stopping import stop
from unimodal.universal import DEPTHS, Way, back, depth, error, half_of_pairs, read_at, ways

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

print("Table 6   the interventions      back     all  places colour texture layout outline   right answers (%): objects, colour")
whole = Way(list(every.values()), list(depths.values()), weight)
for k in ("both", "cut6", "cut9", "release6", "release9", "keep6", "small6", "small9", "small6_fixed", "small9_fixed", "t_both", "t_cut6"):
    all_, alone = rho(trained(k), ends)
    right = other["right"].get(k)
    print(f"  {k:28s} {back(whole.locate(trained(k).mean(0))[1]):6.2f}   {all_:5.2f}   " + "   ".join(f"{q:.2f}" for q in alone) + (f"     {100 * right[0]:.1f}  {100 * right[1]:.1f}" if right else ""), flush=True)

print("Table 7   the search for the best layer stops at the first significant decline")
kept_time = {n: v / v[-1] for n, v in np.load(f"{R}/speed.npz").items()}
images = {t: int(tasks(f"images|{t}")[0]) for t in TASKS}
for text, networks in (("11 networks, on which the test was chosen", ELEVEN), ("12 other networks", DEEP + LARGE), ("all", ELEVEN + DEEP + LARGE)):
    rows = []
    for n in networks:
        for t in TASKS:
            a = tasks(f"probe|{n}|{t}")  # [layers, 2]: leave-one-out on the training images, test images
            chosen, computed = stop(a[:, 0], images[t])
            best = int(a[:, 0].argmax()) + 1
            rows.append((a[-1, 1], a[chosen - 1, 1], a[best - 1, 1], computed / len(a), chosen / len(a), kept_time[n][chosen - 1], chosen == best))
    last, rate, full, computed, kept, seconds, same = 100 * np.mean(np.array(rows, float), 0)
    print(f"  {text:42s} right answers: last layer {last:.1f} %, stop {rate:.1f} %, all layers looked at {full:.1f} %;  computed {computed:.0f} %, kept {kept:.0f} % of the layers, {seconds:.0f} % of the time;  the same layer as all layers in {same:.0f} % of {len(rows)} cases")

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

print("Table 11   transformers that were trained for other tasks: rho of the five classifications, rho of segmentation, step back")
looks, names = read("other_training")
for n, task in OTHER.items():
    if f"looks|{n}" in names:
        print(f"  {task:13s} {n:46s} {rho(looks(f'looks|{n}'), ends, draws=60)[0]:.2f}  {one_task(looks(f'names|{n}'), 16):.2f}  {back(whole.locate(looks(f'looks|{n}').mean(0))[1]):.3f}", flush=True)
