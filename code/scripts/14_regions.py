"""ln d' of small regions in the layers of public transformers (Section 3.4, Tables 9 and 10, Appendix E):   python scripts/14_regions.py <pictures> <networks> [grey]

<pictures>   names     ADE20K: the names of things and stuff (segmentation)
             boxes     COCO: kinds of things (kind), distances to the four sides of the box (box), kinds of the things in the boxes (roi)
             looks     ADE20K: parts, borders of objects (edge), colour, directions of strokes (stroke), place in the picture (place)
             joints    COCO: the joints of people (pose)
             depth     SUN RGB-D: depth, directions of surfaces (normal)
             videos    YouTube-VOS: the objects and the background of one video (track);  grey: the frames without their colours
<networks>   eleven | new | amount | <name of a network in timm> ...

reads   data/regions/ (scripts/13_region_labels.py), data/ade.npy (scripts/1_images.py)
writes  tables/regions_<pictures>.npz: <task>|<network> = ln d' [2 halves, at most 14 layers, pairs of classes];  networks that are there already are not measured again

One sample is one token.  The pictures are halved at random, and each half once more;  all tokens of a picture are in the same part."""

import gc
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import SETS
from unimodal.networks import Tokens, pictures
from unimodal.ratio import ratio
from unimodal.regions import Moments, borders, inside, majority, means, quarters, smallest_box, strokes, surfaces

DEVICE, FOLDER = "cuda", "data/regions"


def load(name):
    return np.load(f"{FOLDER}/{name}.npy", mmap_mode="r")


def on(a, kind=torch.long):
    return torch.from_numpy(np.asarray(a).astype(np.int64 if kind == torch.long else np.float32)).to(DEVICE)


def table_of(names):
    """number of a name -> its place in the list, len(names) for all others"""
    look = torch.full((65536,), len(names), device=DEVICE)
    look[on(names)] = torch.arange(len(names), device=DEVICE)
    return look


class Task:
    """x        the pictures;  use: which of them;  part: the part 0 ... 3 of every picture
    kinds    {task: number of classes}
    same     {task: another task with the same samples}
    answers(i, y, z)  ->  task, features [layers, samples, p], class of every sample, its part;   i: numbers of the pictures, y: the pictures, z: their tokens [layers, n, g * g, p]"""

    same, least = {}, 1

    def tokens(self, i, z):
        """all tokens as samples"""
        return z.flatten(1, 2), on(self.part[i])[:, None].expand(-1, z.shape[2]).reshape(-1)

    def pairs(self, task, kept):
        a, b = np.triu_indices(len(kept), 1)
        return kept[a], kept[b]


class Names(Task):
    def __init__(self, known):
        self.x, self.maps, self.use = np.load("data/ade.npy", mmap_mode="r"), load("ade_names"), np.load(f"{FOLDER}/ade_learn.npy")
        self.part = np.zeros(len(self.x), int)
        self.part[self.use] = quarters(len(self.use))
        self.look, self.kinds = table_of(known["names"]), {"names": len(known["names"])}

    def answers(self, i, y, z):
        g = int(z.shape[2] ** 0.5)
        x, part = self.tokens(i, z)
        yield "names", x, majority(self.look[on(self.maps[i])], g, g, self.kinds["names"]).reshape(-1), part


class Looks(Names):
    same = {"stroke": "colour", "place": "colour"}

    def __init__(self, known):
        super().__init__(known)
        self.parts, self.objects, self.look = load("ade_parts"), load("ade_objects"), table_of(known["parts"])
        self.colours, self.strokes = (on(known[k], torch.float) for k in ("colour", "stroke"))
        self.kinds = {"parts": len(known["parts"]), "edge": 5, "colour": 40, "stroke": 40, "place": 16}

    def answers(self, i, y, z):
        g = int(z.shape[2] ** 0.5)
        x, part = self.tokens(i, z)
        quarter = torch.arange(g, device=DEVICE) * 4 // g
        yield "parts", x, majority(self.look[on(self.parts[i])], g, g, self.kinds["parts"]).reshape(-1), part
        yield "edge", x, borders(on(self.objects[i]), g), part
        yield "colour", x, torch.cdist(means(y, g), self.colours[None]).argmin(2).reshape(-1), part
        yield "stroke", x, torch.cdist(strokes(y, g), self.strokes[None]).argmin(2).reshape(-1), part
        yield "place", x, (quarter[:, None] * 4 + quarter[None]).reshape(-1).repeat(len(i)), part


class Boxes(Task):
    same = {f"box{s}": "box0" for s in (1, 2, 3)}

    def __init__(self, known):
        self.x, boxes = load("coco"), np.load(f"{FOLDER}/coco_boxes.npy")
        self.boxes = boxes[boxes[:, 6] >= 0.5, :6]  # half of the box or more is inside the square
        self.use, self.part = np.arange(len(self.x)), quarters(len(self.x))
        self.first = np.searchsorted(self.boxes[:, 0], np.arange(len(self.x) + 1))
        self.kinds, self.levels = {"kind": 81, "roi": 80, **{f"box{s}": 4 for s in range(4)}}, {}

    def of(self, i):
        """the boxes of some pictures, with the place of the picture in the list instead of its number"""
        b = [self.boxes[self.first[k] : self.first[k + 1]].copy() for k in i]
        for n, v in enumerate(b):
            v[:, 0] = n
        return on(np.concatenate(b), torch.float)

    def quarters_of_distance(self, g):
        """the three values that cut each of the four distances into four levels of the same size, from the first 4,000 pictures"""
        if g not in self.levels:
            d = [d[kind < 80] for kind, d in (smallest_box(self.of(range(a, a + 250)), 250, g) for a in range(0, 4000, 250))]
            d = torch.cat(d)
            torch.manual_seed(0)
            self.levels[g] = torch.quantile(d[torch.randperm(len(d), device=DEVICE)[:200000]], torch.tensor([0.25, 0.5, 0.75], device=DEVICE), dim=0)
        return self.levels[g]

    def answers(self, i, y, z):
        g = int(z.shape[2] ** 0.5)
        x, part = self.tokens(i, z)
        boxes = self.of(i)
        kind, distance = smallest_box(boxes, len(i), g)
        levels = self.quarters_of_distance(g)
        yield "kind", x, kind.reshape(-1), part
        for s in range(4):
            yield f"box{s}", x, torch.where(kind < 80, torch.bucketize(distance[..., s].contiguous(), levels[:, s].contiguous()), -1).reshape(-1), part
        picture = boxes[:, 0].long()
        weight = inside(boxes, g)
        yield "roi", torch.stack([torch.einsum("btp,bt->bp", q[picture], weight) for q in z]), boxes[:, 1].long(), on(self.part[i])[picture]


class Joints(Task):
    kinds = {"pose": 17}

    def __init__(self, known):
        self.x, self.joints = load("coco"), np.load(f"{FOLDER}/coco_joints.npy")
        self.part, self.use = quarters(len(self.x)), np.unique(self.joints[:, 0]).astype(int)
        self.first = np.searchsorted(self.joints[:, 0], np.arange(len(self.x) + 1))

    def answers(self, i, y, z):
        g = int(z.shape[2] ** 0.5)
        joints = [self.joints[self.first[k] : self.first[k + 1]] for k in i]
        picture, (kind, x, y) = on(np.repeat(np.arange(len(i)), [len(j) for j in joints])), on(np.concatenate(joints)[:, 1:], torch.float).T
        yield "pose", z[:, picture, (y * g / 256).long() * g + (x * g / 256).long()], kind.long(), on(self.part[i])[picture]


class Depth(Task):
    kinds = {"depth": 4, "normal": 40}

    def __init__(self, known):
        self.x, self.depth, self.normal = load("sun"), load("sun_depth"), load("sun_normal")
        self.use = np.arange(len(self.x))
        self.part = self.use // 8 % 4  # neighbours in the list are often the same room
        self.levels, self.directions = on(known["depth"], torch.float), on(known["normal"], torch.float)

    def answers(self, i, y, z):
        depth, normal = surfaces(self.depth[i], self.normal[i], int(z.shape[2] ** 0.5), DEVICE)
        x, part = self.tokens(i, z)
        yield "depth", x, torch.where(depth.isnan(), -1, torch.bucketize(depth.nan_to_num(0), self.levels)).reshape(-1), part
        yield "normal", x, torch.where(normal.isnan().any(2), -1, (normal.nan_to_num(0) @ self.directions.T).argmax(2)).reshape(-1), part


class Videos(Task):
    """a class is one object, or the background, of one video;  at most seven objects;  pairs only inside a video"""

    MOST, least = 8, 3

    def __init__(self, known):
        self.x, self.objects, self.video, quarter = load("vos"), load("vos_objects"), np.load(f"{FOLDER}/vos_video.npy"), np.load(f"{FOLDER}/vos_quarter.npy")
        self.use, self.part = np.arange(len(self.x)), np.array([0, 2, 1, 3])[quarter]  # the first and the third quarter of a video are one half
        seen = torch.zeros((int(self.video.max()) + 1) * self.MOST, dtype=torch.bool, device=DEVICE)
        for a in range(0, len(self.x), 512):
            o = on(self.objects[a : a + 512])
            seen[(on(self.video[a : a + 512])[:, None, None] * self.MOST + o)[o < self.MOST]] = True
        self.seen = torch.nonzero(seen)[:, 0].cpu().numpy()
        self.row = torch.full((len(seen),), -1, device=DEVICE)
        self.row[on(self.seen)] = torch.arange(len(self.seen), device=DEVICE)
        self.kinds = {"track": len(self.seen)}

    def answers(self, i, y, z):
        g = int(z.shape[2] ** 0.5)
        k = majority(on(self.objects[i]).clamp_max(self.MOST), g, g, self.MOST)
        x, part = self.tokens(i, z)
        yield "track", x, torch.where(k >= 0, self.row[on(self.video[i])[:, None] * self.MOST + k.clamp_min(0)], -1).reshape(-1), part

    def pairs(self, task, kept):
        video = self.seen[kept] // self.MOST
        end = np.searchsorted(video, video, "right")
        a = np.repeat(np.arange(len(kept)), end - np.arange(len(kept)) - 1)
        return kept[a], kept[np.concatenate([np.arange(i + 1, e) for i, e in enumerate(end)])]


TASKS = {"names": Names, "boxes": Boxes, "looks": Looks, "joints": Joints, "depth": Depth, "videos": Videos}

if __name__ == "__main__":
    which, grey = sys.argv[1], "grey" in sys.argv
    task = TASKS[which](dict(np.load(f"{FOLDER}/classes.npz")))
    os.makedirs("tables", exist_ok=True)
    path = f"tables/regions_{which}{'_grey' if grey else ''}.npz"
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for name in [n for a in sys.argv[2:] if a != "grey" for n in SETS.get(a, [a])]:
        if any(k.endswith(f"|{name}") for k in out):
            continue
        start, net, sums = time.time(), Tokens(name, most=14), {}
        for a in range(0, len(task.use), 64):
            i = task.use[a : a + 64]
            y = pictures(task.x[i], DEVICE)
            if grey:
                y = (y * torch.tensor([0.299, 0.587, 0.114], device=DEVICE)[None, :, None, None]).sum(1, keepdim=True).expand(-1, 3, -1, -1)
            for t, x, label, part in task.answers(i, y, net.run(y)):
                if t not in sums:
                    sums[t] = Moments(len(x), task.kinds[t], x.shape[2], like=sums.get(task.same.get(t)), device=DEVICE)
                sums[t].add(x, label, part)
        del net
        gc.collect()
        torch.cuda.empty_cache()
        v = {t: m.table(*task.pairs(t, m.kept(task.least))) for t, m in sums.items()}
        if which == "boxes":
            v = {"kind": v["kind"], "box": np.concatenate([v[f"box{s}"] for s in range(4)], 2), "roi": v["roi"]}
        out |= {f"{t}|{name}": q for t, q in v.items()}
        np.savez(path, **out)
        r = {t: ratio(q.astype(float), [slice(0, q.shape[2])], np.full(q.shape[2], 1 / q.shape[2]))["rho"] for t, q in v.items()}
        print(f"{name:44s} " + "  ".join(f"{t} {q:.3f}" for t, q in r.items()) + f"   {time.time() - start:.0f} s", flush=True)
