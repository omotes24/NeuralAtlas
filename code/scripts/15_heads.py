"""The scores of detection and segmentation by layer (Section 5.1, Figure 11, Appendix M.2):   python scripts/15_heads.py detection | segmentation <networks>

detection      the head of unimodal/detection.py learns on 29,320 images of COCO (6 passes) and is tested on 4,952 images of the validation part:  AP, AP50
segmentation   one linear map after a normalisation learns on 25,574 images of ADE20K (8 passes) and is tested on the 2,000 images of the validation part:  mean IoU of 173 names
<networks>     eleven | <name of a network in timm> ...

reads   data/regions/ (scripts/13_region_labels.py), data/ade.npy (scripts/1_images.py)
writes  tables/heads_<task>.npz: <network> = [at most 14 layers, 3 (all images, the even ones, the odd ones)] or, for detection, [layers, 3, 2 (AP, AP50)];  networks that are there already are not measured again

The transformer is not changed.  Every layer has its own head;  all heads start with the same weights and see the same images in the same order."""

import gc
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.detection import Head, average_precision, found, loss, targets
from unimodal.names import SETS
from unimodal.networks import Tokens, pictures

DEVICE, FOLDER, BATCH = "cuda", "data/regions", 64


def batches(numbers, passes):
    """the numbers of the images of every step, and which of them are mirrored"""
    rng = np.random.default_rng(0)
    for _ in range(passes):
        order = rng.permutation(len(numbers))
        for i in range(0, len(numbers) - BATCH + 1, BATCH):
            yield np.sort(numbers[order[i : i + BATCH]]), rng.random(BATCH) < 0.5


def mirrored(x, turn):
    x = np.array(x)
    x[turn] = x[turn][:, :, ::-1]
    return x


def optimiser(weights, steps, decay):
    adam = torch.optim.AdamW(weights, lr=1e-3, weight_decay=decay, fused=True)
    return adam, torch.optim.lr_scheduler.OneCycleLR(adam, 1e-3, total_steps=steps + 1, pct_start=0.05)


def step(adam, rate):
    adam.step()
    adam.zero_grad(set_to_none=True)
    rate.step()


class Detection:
    def __init__(self):
        self.x, self.test = np.load(f"{FOLDER}/coco.npy", mmap_mode="r"), np.load(f"{FOLDER}/coco_val.npy", mmap_mode="r")
        self.boxes, self.right = (b[(b[:, 4] - b[:, 2] > 1) & (b[:, 5] - b[:, 3] > 1)] for b in (np.load(f"{FOLDER}/coco_boxes.npy"), np.load(f"{FOLDER}/coco_val_boxes.npy")))
        self.first = np.searchsorted(self.boxes[:, 0], np.arange(len(self.x) + 1))

    def of(self, i, turn):
        """the boxes of some images, with the place of the image in the list instead of its number"""
        b = np.concatenate([np.concatenate([np.full((self.first[k + 1] - self.first[k], 1), n), self.boxes[self.first[k] : self.first[k + 1], 1:]], 1) for n, k in enumerate(i)])
        m = turn[b[:, 0].astype(int)]
        b[m, 2], b[m, 4] = 256 - b[m, 4], 256 - b[m, 2].copy()
        return torch.from_numpy(b).float().to(DEVICE)

    def __call__(self, net, pool, passes=6):
        z = net.run(pictures(self.x[:2], DEVICE))
        g = 2 * round(z.shape[2] ** 0.5)
        torch.manual_seed(0)
        start = Head(z.shape[3])
        heads = nn.ModuleList(Head(z.shape[3]) for _ in z)
        for h in heads:
            h.load_state_dict(start.state_dict())
        heads.to(DEVICE)
        adam, rate = optimiser(heads.parameters(), passes * (len(self.x) // BATCH), 0.05)
        for i, turn in batches(np.arange(len(self.x)), passes):
            kind, distance = targets(self.of(i, turn), BATCH, g)
            for h, tokens in zip(heads, net.run(pictures(mirrored(self.x[i], turn), DEVICE))):
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    out = h(tokens)
                loss(out, kind, distance).backward()
                nn.utils.clip_grad_norm_(h.parameters(), 5.0)
            step(adam, rate)
        heads.eval()
        given = [[] for _ in heads]
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
            for a in range(0, len(self.test), BATCH):
                for h, tokens, list_ in zip(heads, net.run(pictures(self.test[a : a + BATCH], DEVICE)), given):
                    list_.append(found(h(tokens)).cpu())
        return np.array(pool.map(average_precision, [(self.right, torch.cat(v)) for v in given], chunksize=1))


class Segmentation:
    def __init__(self):
        self.x, self.maps, self.learn = np.load("data/ade.npy", mmap_mode="r"), np.load(f"{FOLDER}/ade_names.npy", mmap_mode="r"), np.load(f"{FOLDER}/ade_learn.npy")
        self.test, names = np.setdiff1d(np.arange(len(self.x)), self.learn), np.load(f"{FOLDER}/classes.npz")["names"]
        self.kinds, self.look = len(names), torch.full((65536,), -1, device=DEVICE)
        self.look[torch.from_numpy(names.astype(np.int64)).to(DEVICE)] = torch.arange(len(names), device=DEVICE)

    def right(self, i, every=1):
        return self.look[torch.from_numpy(self.maps[i][:, ::every, ::every].astype(np.int64)).to(DEVICE)]

    def __call__(self, net, pool, passes=8):
        z = net.run(pictures(self.x[:2], DEVICE))
        layers, k, p, g = len(z), self.kinds, z.shape[3], round(z.shape[2] ** 0.5)
        norms = nn.ModuleList(nn.BatchNorm1d(p, affine=False) for _ in z).to(DEVICE)
        w, b = nn.Parameter(torch.zeros(layers, p, k, device=DEVICE)), nn.Parameter(torch.zeros(layers, 1, k, device=DEVICE))
        adam, rate = optimiser([w, b], passes * (len(self.learn) // BATCH), 0.01)

        def scores(z):
            x = torch.stack([norm(q.flatten(0, 1)) for norm, q in zip(norms, z)])
            return (torch.bmm(x, w) + b).reshape(-1, g, g, k).permute(0, 3, 1, 2)

        for i, turn in batches(self.learn, passes):
            right, m = self.right(i, 4), torch.from_numpy(turn).to(DEVICE)
            right[m] = right[m].flip(2)
            s = F.interpolate(scores(net.run(pictures(mirrored(self.x[i], turn), DEVICE))), size=64, mode="bilinear", align_corners=False)
            (F.cross_entropy(s, right.repeat(layers, 1, 1), ignore_index=-1) * layers).backward()
            step(adam, rate)
        norms.eval()
        count = torch.zeros(layers, 2, k, k, dtype=torch.float64, device=DEVICE)  # [layer, even or odd image, right name, given name]
        with torch.no_grad():
            for a in range(0, len(self.test), 16):
                i = self.test[a : a + 16]
                right, odd = self.right(i), torch.arange(a, a + len(i), device=DEVICE)[:, None, None] % 2
                for l, s in enumerate(scores(net.run(pictures(self.x[i], DEVICE))).unflatten(0, (layers, -1))):
                    given = F.interpolate(s, size=256, mode="bilinear", align_corners=False).argmax(1)
                    for h in (0, 1):
                        m = (right >= 0) & (odd == h)
                        count[l, h] += torch.bincount(right[m] * k + given[m], minlength=k * k).view(k, k)
        c = count.cpu().numpy()
        return np.array([[mean_iou(q) for q in (v.sum(0), v[0], v[1])] for v in c])


def mean_iou(count):
    """count [right name, given name]  ->  the mean IoU of the names that occur"""
    right, given, both = count.sum(1), count.sum(0), np.diag(count)
    return (both[right > 0] / (right + given - both)[right > 0]).mean()


if __name__ == "__main__":
    pool = Pool(14)  # one layer each
    task, path = {"detection": Detection, "segmentation": Segmentation}[sys.argv[1]](), f"tables/heads_{sys.argv[1]}.npz"
    os.makedirs("tables", exist_ok=True)
    out = dict(np.load(path)) if os.path.exists(path) else {}
    passes = [int(a) for a in sys.argv[2:] if a.isdigit()]  # another number of passes, for a trial
    for name in [n for a in sys.argv[2:] if not a.isdigit() for n in SETS.get(a, [a])]:
        if name in out:
            continue
        start, net = time.time(), Tokens(name, most=14)
        out[name] = task(net, pool, *passes)
        np.savez(path, **out)
        print(f"{name:44s} " + " ".join(f"{100 * np.ravel(q)[0]:.1f}" for q in out[name]) + f"   {time.time() - start:.0f} s", flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    pool.close()
    pool.join()
