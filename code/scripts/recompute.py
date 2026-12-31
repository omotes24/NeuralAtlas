"""The main numbers of the paper, computed again from the measured values in results/   (numpy and scipy only, no images and no GPU, about four minutes)

results/ade.npz             ln d' of 3,786 pairs of classes of ADE20K in the layers of the 61 transformers and of ImageGPT [2 halves of the images, layers, pairs]
results/ade_new.npz, ade_between.npz      the same for the other transformers;  between.json: how they were chosen
results/rho.json            rho of all transformers as it stands in the paper
results/ade_other.npz       the same for the networks of the small regions that are not among the 61
results/coco.npz            the same for 4,306 pairs of classes of COCO in 48 networks;  coco_new.npz, coco_between.npz: other transformers
results/imagenet_names.npz  ln d' of 20,000 pairs of the 1,000 names of ImageNet (validation images) [2, layers, pairs]
results/regions.npz         ln d' of small regions: 13 tasks in 11 networks (<task>|<network>);  track_grey: the videos without their colours;  regions_all.json: rho of the tasks in all transformers
results/amount.npz          the 22 ViT-B that were taught with 12.8 million to 12.8 billion pairs of images and texts: looks (as ade.npz), names (segmentation), probe (as tasks.npz)
results/heads.npz           scores by layer (all images, two halves) of heads on the frozen tokens: detection (AP, AP50), segmentation (mIoU)
results/other_training.npz  networks that were trained for other tasks: looks (as ade.npz), names (segmentation)
results/trained.npz         the networks that were trained for the interventions
results/value.npz           the value of the names and of four looks in the layers of 41 public transformers [layers, tokens (positions, class), components, (value, standard error)]
results/go_on.npz           four public transformers that went on learning with the colour task: <network>|<run>|before, after, both (after, with the class token) = ln d', right = rates of right answers, value = value of the mean colour [layers, tokens, loss (object task, colour task)]
results/tasks.npz           16 tasks of VTAB: ln d' in the layers of 11 networks (pairs), rates of right answers of linear probes (probe)
results/speed.npz           milliseconds for one image when only the first 1, 2, ... blocks of a network are kept
results/elevation.npz       the elevation of a toy, with and without the input embedding
results/other.json          values whose tables are too large for this repository
The numbers of the formula for the layers in between come from scripts/between.py.
ade_labels.npz, coco_labels.npz and region_classes.npz hold the classes of the images and of the small regions;  they are not needed here.
ln d' is stored in whole numbers of 1/5000 (in trained.npz as it is)."""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
from unimodal.names import AMOUNT, BIG, BLOCKS, DEEP, ELEVEN, GO_ON, LARGE, LATER, NAMED, NEW, OTHER, REGIONS, TASKS
from unimodal.ratio import classifications, only, ratio, rebuilt, rho
from unimodal.reach import by_chance, lost, span
from unimodal.reason import factors, place_on_line
from unimodal.stopping import stop
from unimodal.universal import DEPTHS, Way, back, depth, error, family, half_of_pairs, read_at, ways

R = f"{HERE}/../results"


def read(name):
    z = np.load(f"{R}/{name}.npz")
    return lambda k: z[k] / 5000 if z[k].dtype == np.int16 else z[k], z.files


def line(name, v):
    v = np.array(v)
    print(f"  {name:44s} networks {len(v):3d}   mean {v.mean():.2f}  least {v.min():.2f}  most {v.max():.2f}", flush=True)


def within(v):
    return (abs(np.array(v) - 1) <= 0.05).sum()


def one_task(v, draws=24):
    return ratio(v, [slice(0, v.shape[2])], np.full(v.shape[2], 1 / v.shape[2]), draws=draws)["rho"]


(ade, _), (coco, _), (trained, _), (tasks, _), (toy, _) = map(read, ("ade", "coco", "trained", "tasks", "elevation"))
other = json.load(open(f"{R}/other.json"))
ends = ade("ends")
sets, weight = classifications(ends)
new, big = {n: ade(n) for n in NEW}, {n: ade(n) for n in BIG}
every = new | big
depths = {n: depth(BLOCKS.get(n, v.shape[1])) for n, v in every.items()}


print("Table 2   the share of the change that one peak explains, rho (the law says 1), and the share that a change in one direction explains")
groups = json.load(open(f"{R}/between.json"))
drawn = set(groups["test 2, drawn at random"]["ade"])


def law(name, v, sets, weight):
    peak, straight = [ratio(q, sets, weight)["rho"] for q in v.values()], [ratio(q, sets, weight, "monotone")["rho"] for q in v.values()]
    print(f"  {name:44s} networks {len(v):3d}   mean {np.mean(peak):.2f}  least {min(peak):.2f}  most {max(peak):.2f}  within 0.05: {within(peak)}   one direction {np.mean(straight):.2f}", flush=True)
    return dict(zip(v, peak)), dict(zip(v, straight))


def together(*files):
    out = {}
    for f in files:
        get, names = read(f)
        out |= {n: get(n) for n in names if n != "ends"}
    return out


listed = {n for g in groups.values() for n in g["ade"]} | set(every)
all_ade = {n: v for n, v in (together("ade_new", "ade_between") | every).items() if n in listed}
peak, straight = law("ADE20K, all transformers", all_ade, sets, weight)
law("  chosen by name and publisher", every, sets, weight)
law("  drawn at random", {n: v for n, v in all_ade.items() if n in drawn}, sets, weight)
law("  others", {n: v for n, v in all_ade.items() if n not in drawn and n not in every}, sets, weight)
print(f"  rho is larger than the share of one direction in {sum(peak[n] > straight[n] for n in peak)} of {len(peak)};  least rho: {min(peak, key=peak.get)}")
apart = np.concatenate([rebuilt(v) for v in all_ade.values()])
print(f"  pairs of classes of all transformers: {len(apart):,};  the trajectory rises again by at most 0.1 in {100 * (apart <= 0.1).mean():.0f} % (the noise of the measurement included)")
seen, (e, (s_, w_)) = {n: coco(n) for n in NEW}, (coco("ends"), classifications(coco("ends")))
listed_coco = {n for g in groups.values() for n in g["coco"]} | set(seen)
law("COCO", {n: v for n, v in (together("coco_new", "coco_between") | seen).items() if n in listed_coco}, s_, w_)
r = []
for n in ELEVEN:
    v = [tasks(f"pairs|{n}|{t}") for t in TASKS if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")]  # fewer images than features: d' is not defined
    s, w = classifications(np.cumsum([0] + [x.shape[2] for x in v]))
    r.append(ratio(np.concatenate(v, 2), s, w)["rho"])
line("VTAB, 16 tasks", r)

print("Table 6 and 7   ADE20K and COCO, the 61 transformers one by one: results/rho.json")
line("ADE20K, 48 transformers", [ratio(v, sets, weight, draws=60)["rho"] for v in new.values()])
line("COCO, 48 transformers", [ratio(v, s_, w_, draws=60)["rho"] for v in seen.values()])
line("ADE20K, 0.4 billion weights or more", [ratio(v, sets, weight, draws=60)["rho"] for v in big.values()])

print("Figure 3, Table 8 and 9   where is the peak of the tasks (depth of the layer with the highest mean ln d', median of the networks), and rho")
regions, measured = read("regions")
where, share = {}, {}
for t in TASKS:
    v = {n: tasks(f"pairs|{n}|{t}") for n in ELEVEN if (n, t) != ("vit_so400m_patch14_siglip_224.webli", "flowers")}
    where[t] = np.median([q.mean((0, 2)).argmax() / (q.shape[1] - 1) for q in v.values()])  # all layers were measured
    share[t] = [one_task(q) for q in v.values()]
for t in REGIONS:
    v = {n: regions(f"{t}|{n}") for n in ELEVEN if f"{t}|{n}" in measured}
    where[t] = np.median([depth(BLOCKS.get(n, q.shape[1]))[q.mean((0, 2)).argmax()] for n, q in v.items()])
    share[t] = [one_task(q) for q in v.values()]
for t in sorted(where, key=where.get, reverse=True):
    print(f"  {REGIONS.get(t, t):32s} peak at the depth {where[t]:.2f}   rho mean {np.mean(share[t]):.2f}  least {min(share[t]):.2f}  within 0.05: {within(share[t])}/{len(share[t])}", flush=True)

print("Section 3.5   the 1,000 names of ImageNet")
names_of, nets = read("imagenet_names")
for n in nets:
    v = names_of(n)
    print(f"  {n:44s} highest at the depth {depth(BLOCKS.get(n, v.shape[1]))[v.mean((0, 2)).argmax()]:.2f}   rho {one_task(v, 12):.2f}", flush=True)

print("Section 3.5   the layer with the highest rate of right answers (leave-one-out on the training images), 35 networks and 16 tasks")
first = ELEVEN + DEEP + LARGE  # the rule for the end of the search was chosen on the first eleven and fixed before the others were scored
best_at = {t: np.array([(lambda a: a.argmax() / (len(a) - 1))(tasks(f"probe|{n}|{t}")[:, 0]) for n in first + LATER]) for t in TASKS}
flat = np.concatenate(list(best_at.values()))
print(f"  the last layer is best in {(flat == 1).sum()} of {len(flat)} cases ({100 * (flat == 1).mean():.0f} %);  in no network: " + ", ".join(t for t in TASKS if not (best_at[t] == 1).any()))
print("  mean depth of the best layer: " + "  ".join(f"{t} {d.mean():.2f}" for t, d in sorted(best_at.items(), key=lambda q: -q[1].mean())), flush=True)

print("Table 4   the value of a component in public transformers: layers with a value above zero / within two standard errors of zero / below zero")
value, _ = read("value")
for text, networks in (("transformers that give the 1,000 names", NAMED), ("pairs of images and texts", AMOUNT)):
    v, s = np.concatenate([value(n)[..., 0].sum(1) for n in networks]), np.concatenate([np.sqrt((value(n)[..., 1] ** 2).sum(1)) for n in networks])
    print(f"  {text:44s} networks {len(networks)}, layers {len(v)}   " + "   ".join(f"{part} {(v[:, i] > 2 * s[:, i]).sum()} / {(abs(v[:, i]) <= 2 * s[:, i]).sum()} / {(v[:, i] < -2 * s[:, i]).sum()}" for i, part in enumerate(("names", "colour", "texture", "layout", "outline"))))

way, halves = ways(every, depths, weight), half_of_pairs(ends)  # the common way (Appendix L)
whole = Way(list(every.values()), list(depths.values()), weight)

print("Table 14, Figure 5   public transformers that went on learning with the colour task;  places on the line between the mean first and the mean last layer of the 61, measured from the first layer")
went, names = read("go_on")
for key in dict.fromkeys(k.rsplit("|", 1)[0] for k in names):
    net, run = key.split("|")
    of, after = way(GO_ON[net.split(",")[0]]), went(f"{key}|after")
    old, now = place_on_line(went(f"{net}|no cut|before").mean(0), of), place_on_line(after.mean(0), of)
    if run == "no cut":
        k, missed = factors(old, now)
        text = f"one factor {k:.2f}, error {100 * missed:.1f} %"
    elif "taken away" in run:
        text = ""
    else:
        front, rear, _ = factors(old, now, int(run.split()[-1]))
        text = f"factors {front:.2f} and {rear:.2f}, error with one factor {100 * factors(old, now)[1]:.1f} %"
    text += "" if "taken away" in run else f" (no change: {100 * np.sqrt((((now - now[0]) - (old - old[0]))[1:] ** 2).mean()):.1f} %)"
    both = f"{rho(went(f'{key}|both'), ends)[1][1]:.2f}" if f"{key}|both" in names else "--"
    right = went(f"{key}|right")
    print(f"  {net:26s} {run:22s} {text:78s} step back {100 * back(now):4.1f} %   rho of colour {rho(after, ends)[1][1]:.2f}, with the class token {both}   right answers {100 * right[0]:.1f}  {100 * right[1]:.1f}", flush=True)

print("Table 17   the best layer between the first and the last peak of the abilities")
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
print(f"  detection: the layer is foretold from the depth of the best layer in networks of other families: +{np.mean([m for m, _ in more]):.1f} on average, better than the last layer in {sum(m > 0 for m, _ in more)} of {len(more)} networks")

print("Table 5   the search for the best layer stops at the first significant decline")
kept_time = {n: v / v[-1] for n, v in np.load(f"{R}/speed.npz").items()}
images = {t: int(tasks(f"images|{t}")[0]) for t in TASKS}
# the layer is also foretold from the best layers of the networks `first`, as far as they are of another family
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

print("Table 18, Section 7   the gain over the last layer, by task and by network")
gain = {(n, t): (lambda a: 100 * (a[stop(a[:, 0], images[t])[0] - 1, 1] - a[-1, 1]))(tasks(f"probe|{n}|{t}")) for n in first + LATER for t in TASKS}
print("  " + "  ".join(f"{t} {np.mean([gain[n, t] for n in first + LATER]):+.1f}" for t in TASKS))
last = {n: np.mean([100 * tasks(f"probe|{n}|{t}")[-1, 1] for t in TASKS]) for n in first + LATER}
more_ = {n: np.mean([gain[n, t] for t in TASKS]) for n in last}
order = [(last[a] - last[b]) * (last[a] + more_[a] - last[b] - more_[b]) < 0 for i, a in enumerate(last) for b in list(last)[:i]]
print(f"  mean gain of a network: {min(more_.values()):.1f} to {max(more_.values()):.1f} points;  {sum(order)} of {len(order)} pairs of networks change their order")

print("Section 6   exceptions")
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

print("Table 10   tasks of small regions in all transformers: rho as it was measured (results/regions_all.json)")
for t, r in json.load(open(f"{R}/regions_all.json")).items():
    both = [[v for n, v in r.items() if ("mixer" in n or "resmlp" in n) == q] for q in (False, True)]
    print(f"  {REGIONS[t]:26s}" + "".join(f" {text}: {len(v):2d} networks, mean {np.mean(v):.2f}, least {min(v):.2f}, within 0.05 {100 * np.mean(abs(np.array(v) - 1) <= 0.05):3.0f} %   " for text, v in zip(("attention", "MLP"), both) if v))

print("Table 11   transformers that were trained for other tasks: rho of the five classifications, rho of segmentation")
looks, names = read("other_training")
for n, task in OTHER.items():
    if f"looks|{n}" in names:
        print(f"  {task:13s} {n:46s} {rho(looks(f'looks|{n}'), ends, draws=60)[0]:.2f}  {one_task(looks(f'names|{n}'), 16):.2f}  {back(whole.locate(looks(f'looks|{n}').mean(0))[1]):.3f}", flush=True)

print("Appendix L   the method with the common way")
print("Table 15   pairs that were not used are foretold (error in per cent of d')")


def show(name, v, x, of, halves):
    said = [of(n).foretell(v[n], x[n], halves) for n in v]
    steps = [back(of(n).locate(v[n].mean(0))[1]) for n in v]
    print(f"  {name:44s} networks {len(v):3d}   " + "  ".join(f"{k} {100 * np.mean([s[k] for s in said]):.1f}" for k in ("place", "depth", "level", "noise")) + f"   largest step back {max(steps):.3f}", flush=True)


show("ADE20K", every, depths, way, halves)
of_coco = ways(seen, depths, w_)
show("COCO", seen, depths, of_coco, half_of_pairs(e))
moved = []
for n in NEW:  # the places that ADE20K gives, for the pairs of COCO
    points = of_coco(n).at(way(n).locate(every[n].mean(0))[1])
    moved.append(error(of_coco(n).own(seen[n], way(n).locate(every[n].mean(0))[1]), ((seen[n].mean(0) - points) @ w_).mean() + points, w_))
print(f"  COCO, with the places from ADE20K: {100 * np.mean(moved):.1f}")
more, names = read("ade_other")
more = {n: more(n) for n in names if n != "ends"}
more_ade = more
show("ADE20K, other networks", more, {n: np.linspace(0, 1, v.shape[1]) for n, v in more.items()}, way, halves)
amount, _ = read("amount")
grown, even = {n: amount(f"looks|{n}") for n in AMOUNT}, np.linspace(0, 1, 12)
show("ADE20K, 12.8 million to 12.8 billion pairs", grown, dict.fromkeys(AMOUNT, even), way, halves)
curves = np.stack([np.mean([(lambda r: r - (r @ weight).mean())(read_at(v[h], depths[n], DEPTHS)) for n, v in every.items()], 0) for h in (0, 1)])
print(f"  the way itself: rho {ratio(curves, sets, weight, draws=60)['rho']:.2f};  total - needed variation at most 0.02 for {100 * (rebuilt(curves) <= 0.02).mean():.1f} % of the pairs")

print("Table 16   one build and one objective, different amounts of training (error in per cent of d')")
nine = {n: regions(f"names|{n}") for n in ELEVEN if family(n) != "clip" and f"names|{n}" in measured}
nine = {n: v for n, v in nine.items() if v.shape[2] == max(q.shape[2] for q in nine.values())}
w_names = np.full(next(iter(nine.values())).shape[2], 1 / next(iter(nine.values())).shape[2])
segments = Way(list(nine.values()), [depth(BLOCKS.get(n, 12)) for n in nine], w_names)
for shown in sorted(set(AMOUNT.values())):
    nets = [n for n in AMOUNT if AMOUNT[n] == shown]
    said = [way(n).foretell(grown[n], even, halves) for n in nets]
    places = {n: way(n).locate(grown[n].mean(0))[1] for n in nets}
    carried = []
    for n in nets:
        v = amount(f"names|{n}")
        m = v.mean(0)
        u = segments.own(v, places[n])
        carried.append([error(u, ((m - p) @ w_names).mean() + p, w_names) for p in (segments.at(even), segments.at(places[n]), segments.locate(m)[2])])
    print(f"  {shown / 1e6:7,.1f} million pairs, {len(nets)} networks   place of the last layer {np.mean([p[-1] for p in places.values()]):.2f}   " + "  ".join(f"{k} {100 * np.mean([s[k] for s in said]):.1f}" for k in ("level", "depth", "place")) + "   segmentation: depth {:.1f}  place {:.1f}  its own place {:.1f}".format(*100 * np.mean(carried, 0)) + f"   rho {np.mean([ratio(grown[n], sets, weight)['rho'] for n in nets]):.2f}", flush=True)

print("Table 9   tasks of small regions: the error (%) when the way of the task is read at the depth or at the place that the layer has in whole pictures")
place = {n: way(n).locate((every | more)[n].mean(0))[1] for n in ELEVEN}
for t, text in REGIONS.items():
    v = {n: regions(f"{t}|{n}") for n in ELEVEN if f"{t}|{n}" in measured}
    pairs = max(x.shape[2] for x in v.values()) if t != "track" else 0
    if pairs:
        x, w = {n: depth(BLOCKS.get(n, 12)) for n in v}, np.full(pairs, 1 / pairs)
        of, missed = ways(v, x, w), []
        for n, q in v.items():
            u = of(n).own(q, place[n])
            missed.append([error(u, (q.mean(0) - p).mean() + p, w) for p in (of(n).at(x[n]), of(n).at(place[n]))])
    r = np.array([one_task(q) for q in v.values()])
    print(f"  {text:26s} rho mean {r.mean():.2f}  least {r.min():.2f}  within 0.05: {(abs(r - 1) <= 0.05).sum()}/{len(r)}" + ("   depth {:.1f}  place {:.1f}".format(*100 * np.mean(missed, 0)) if pairs else ""), flush=True)

print("Table 20   the interventions in a network with convolutions      back     all  places colour texture layout outline   right answers (%): objects, colour      (t_both, t_cut6: a transformer)")
for k in ("both", "cut6", "cut9", "release6", "release9", "keep6", "small6", "small9", "small6_fixed", "small9_fixed", "t_both", "t_cut6"):
    all_, alone = rho(trained(k), ends)
    right = other["right"].get(k)
    print(f"  {k:28s} {back(whole.locate(trained(k).mean(0))[1]):6.2f}   {all_:5.2f}   " + "   ".join(f"{q:.2f}" for q in alone) + (f"     {100 * right[0]:.1f}  {100 * right[1]:.1f}" if right else ""), flush=True)

print("Appendix I.1   neighbouring blocks of trained transformers change places")
swapped = [np.mean(r["exchange"]) / np.mean((np.array(r["left_out"])[1:] + np.array(r["left_out"])[:-1]) / 2) for r in other["exchange"].values()]
print(f"  {min(swapped):.1f} to {max(swapped):.1f} times the change when one block is left out ({len(swapped)} networks)")
