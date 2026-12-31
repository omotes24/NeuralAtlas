"""Both ends of the common way, calculated from images and names without any trained network (Section 6.4, Appendix L)

python scripts/17_two_ends.py features [coco]      reads   data/ade.npy, data/ade_names.npy (scripts/1_images.py ade;  scripts/1_images.py names), or those of COCO
                                                   writes  data/ends_features.npy (8.8 GB), data/ends_things.npz
python scripts/17_two_ends.py measure [coco]       reads   these files and data/ade_labels.npz, or data/coco_labels.npz
                                                   writes  data/two_ends.npz, or data/two_ends_coco.npz: ln d' of the pairs of classes at the start (start|p), at the end (end|p), and at the end when the names are dealt out at random (dealt|768)

p is the number of features: the numbers of features of the 61 networks, for COCO 768.  The features are drawn from 16,384 without repetition, up to 8 times."""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.eye import Eye

MANY, STEP, FLOOR, dev = 16384, 8, 0.05, "cuda"
IMAGES = "coco" if "coco" in sys.argv else "ade"
WIDTHS = (768,) if IMAGES == "coco" else (192, 256, 320, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 2048, 3072, 4096)


def features():
    """for every thing in every image: the sum of the features over the places that the thing covers, divided by the number of places of the image"""
    x, maps = np.load(f"data/{IMAGES}.npy", mmap_mode="r"), np.load(f"data/{IMAGES}_names.npy")
    names, number = np.unique(maps, return_inverse=True)
    number = torch.tensor(number.reshape(len(x), -1))
    things = sum(len(np.unique(m)) for m in maps)
    eye, start = Eye(dev), time.time()
    batch = lambda i: torch.from_numpy(np.array(x[i : i + STEP])).to(dev)
    eye.standardize(batch(i) for i in range(0, len(x), STEP * 32))
    weights = torch.randn(eye.number, MANY, generator=torch.Generator(device=dev).manual_seed(77), device=dev) / eye.number**0.5
    out = np.lib.format.open_memmap("data/ends_features.npy", mode="w+", dtype=np.float16, shape=(things, MANY))
    who, name, count = [], [], 0
    with torch.no_grad():
        for i in range(0, len(x), STEP):
            r = (eye.values(batch(i)) @ weights).clamp_(min=0)
            n = number[i : i + STEP].to(dev)
            thing, where = torch.unique(n + torch.arange(len(n), device=dev)[:, None] * len(names), return_inverse=True)
            s = torch.zeros(len(thing), MANY, device=dev)
            for q in range(len(n)):
                s.index_add_(0, where[q], r[q])
            out[count : count + len(thing)] = (s / n.shape[1]).half().cpu().numpy()
            count += len(thing)
            who.append((thing // len(names) + i).cpu())
            name.append((thing % len(names)).cpu())
            if i % (STEP * 200) == 0:
                print(i, f"{time.time() - start:.0f} s", flush=True)
    assert count == things
    out.flush()
    np.savez("data/ends_things.npz", who=torch.cat(who).numpy(), name=torch.cat(name).numpy(), names=names)


class Classes:
    """d'^2 of all pairs of classes.  The difference of the means comes once from each half of the images of a class, the covariance within the classes from all images: the estimate is not biased"""

    def __init__(self, y, half):
        kept = [k for k in np.unique(y[y >= 0]) if min((y[half == 0] == k).sum(), (y[half == 1] == k).sum()) >= 40]
        order = np.concatenate([np.flatnonzero(y == k) for k in kept])
        self.n, self.pairs, self.free = len(kept), np.triu_indices(len(kept), 1), len(order) - 2 * len(kept)
        self.order = torch.tensor(order, device=dev)
        self.label = torch.tensor(np.concatenate([np.full((y == k).sum(), i) for i, k in enumerate(kept)]), device=dev)
        self.part = torch.tensor(half[order], device=dev)

    def __call__(self, x):
        x = x[self.order].double()
        p, s, means = x.shape[1], x.T @ x, []
        for h in (0, 1):
            i = self.part == h
            n = torch.bincount(self.label[i], minlength=self.n)[:, None]
            m = torch.zeros(self.n, p, dtype=x.dtype, device=dev).index_add_(0, self.label[i], x[i]) / n
            s -= (m * n).T @ m
            means.append(m)
        c = means[0] @ torch.cholesky_solve(means[1].T, torch.linalg.cholesky(s / self.free))
        d = c.diagonal()
        return ((d[:, None] + d[None] - c - c.T) * (self.free - p - 1) / self.free).cpu().numpy()[self.pairs]


def measure():
    labels = {k: v.astype(int) for k, v in np.load(f"data/{IMAGES}_labels.npz").items()}
    first = labels[next(iter(labels))]
    draw, half = np.random.default_rng(7), np.zeros(len(first), int)
    for k in np.unique(first):
        i = draw.permutation(np.flatnonzero(first == k))
        half[i[len(i) // 2 :]] = 1
    classes = [Classes(y, half) for y in labels.values()]
    out = {"ends": np.cumsum([0] + [len(c.pairs[0]) for c in classes])}
    z, r = np.load("data/ends_things.npz"), np.load("data/ends_features.npy", mmap_mode="r")
    who, name = (torch.tensor(z[k], device=dev).long() for k in ("who", "name"))
    value = torch.randn(len(z["names"]), MANY, generator=torch.Generator(device=dev).manual_seed(20), device=dev)  # one random number for every name and feature
    dealt = name[torch.randperm(len(name), generator=torch.Generator(device=dev).manual_seed(5), device=dev)]
    for end, of in (("start", None), ("end", name), ("dealt", dealt)):
        x = torch.zeros(int(who.max()) + 1, MANY, device=dev)
        for i in range(0, len(who), 10000):
            y = torch.from_numpy(np.array(r[i : i + 10000])).to(dev).float()
            x.index_add_(0, who[i : i + 10000], y if of is None else y * value[of[i : i + 10000]])
        x = x - x.mean(0)
        x = x / x.std(0).clamp(min=1e-6)
        for p in WIDTHS if end != "dealt" else (768,):
            d = np.mean([np.concatenate([c(x[:, k * p : (k + 1) * p]) for c in classes]) for k in range(min(8, MANY // p))], 0)
            out[f"{end}|{p}"] = 0.5 * np.log(np.maximum(d, FLOOR))
            print(end, p, *(f"{out[f'{end}|{p}'][a:b].mean():.3f}" for a, b in zip(out["ends"], out["ends"][1:])), flush=True)
    np.savez("data/two_ends_coco.npz" if IMAGES == "coco" else "data/two_ends.npz", **out)


if __name__ == "__main__":
    {"features": features, "measure": measure}[sys.argv[1]]()
