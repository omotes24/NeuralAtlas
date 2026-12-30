"""A network of 12 blocks learns the object task and the colour task;  the gradient of the colour task can be kept from the first blocks (Section 7, Table 6)

python scripts/6_train.py --out both                                            no block is cut off
python scripts/6_train.py --out cut6 --cut 6                                    the gradient of the colour task does not reach the input embedding and the blocks 1-6
python scripts/6_train.py --out cut9 --cut 9
python scripts/6_train.py --out release6 --start nets/cut6/1.pt --shows 3.072e6 --lr 1e-3             the cut is taken away, and the training goes on
python scripts/6_train.py --out keep6 --start nets/cut6/1.pt --cut 6 --shows 3.072e6 --lr 1e-3        the cut stays, and the training goes on
python scripts/6_train.py --out t_both --net transformer --shows 5.12e6         the transformer;  t_cut6: with --cut 6

reads   data/imagenet (scripts/5_imagenet.py)
writes  nets/<out>/<share of the training>.pt: the network, and [loss, share of right answers] of both tasks on images from which it has not learned"""

import argparse
import os
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.models import Net, load, save
from unimodal.tasks import Colour, crop, groups, rate

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--net", default="conv", choices=("conv", "transformer"))
p.add_argument("--cut", type=int, default=0, help="the gradient of the colour task does not reach the blocks 1 ... cut")
p.add_argument("--start", help="go on from this network;  the output layer of the colour task is new")
p.add_argument("--shows", type=float, default=10.24e6, help="number of images shown, repetitions included")
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--marks", default="0.1,0.25,0.5", help="shares of the training after which the network is saved")
p.add_argument("--files", type=int, default=63)
p.add_argument("--folder", default="data/imagenet")
a = p.parse_args()

dev, start = "cuda", time.time()
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
os.makedirs(f"nets/{a.out}", exist_ok=True)


def file(i):
    return np.load(f"{a.folder}/x_{i:02d}.npy", mmap_mode="r"), torch.from_numpy(np.load(f"{a.folder}/y_{i:02d}.npy").astype(np.int64))


def batches(together=2):
    """batches without end: files in a new order in every round, two at a time on the card, mixed;  the next two are read while the present ones are used"""
    order, box, ready, free = np.random.RandomState(11), [], threading.Semaphore(0), threading.Semaphore(1)

    def read():
        while True:
            for g in np.array_split(order.permutation(a.files), max(1, a.files // together)):
                parts = [file(i) for i in g]
                parts = torch.from_numpy(np.concatenate([x for x, _ in parts])), torch.cat([y for _, y in parts])
                free.acquire()
                box.append(parts)
                ready.release()

    threading.Thread(target=read, daemon=True).start()
    while True:
        ready.acquire()
        x, y = (v.to(dev) for v in box.pop())
        free.release()
        for i in torch.randperm(len(x), device=dev).split(a.batch):
            if len(i) == a.batch:
                yield x[i], y[i]
        del x, y


net = (load(a.start, dev)[0] if a.start else Net(a.net)).to(dev, memory_format=torch.channels_last)
first = torch.from_numpy(np.array(file(0)[0]))
torch.manual_seed(5)
colour = Colour(net.norm.normalized_shape[0], Colour.find_borders([crop(first[i : i + 512].to(dev)) for i in range(0, len(first) - 511, 512)])).to(dev)
torch.manual_seed(1)
opt, scaler = torch.optim.AdamW(groups((net, colour), a.wd), lr=a.lr), torch.amp.GradScaler("cuda")
weights = [w for g in opt.param_groups for w in g["params"]]


def front(v):
    """the input embedding and the blocks 1 ... cut;  in the transformer they are computed twice to save memory, which changes nothing else"""
    x = net.embed(v.to(memory_format=torch.channels_last))
    for b in net.blocks[: a.cut]:
        x = checkpoint(b, x, use_reentrant=False) if net.kind == "transformer" else b(x)
    return x


def back(x):
    for b in net.blocks[a.cut :]:
        x = b(x)
    return net.norm(x.mean((2, 3)))


@torch.no_grad()
def test():
    x, y = file(63)  # never used for the training
    net.eval()
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(1)
    r = np.zeros(4)
    for i in range(0, len(x), 256):
        v, c = torch.from_numpy(np.array(x[i : i + 256])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1, y[i : i + 256].to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            h = net.last(v.to(memory_format=torch.channels_last))
            o, (q, s) = net.head(h).float(), colour(h, v)
        r += [float(F.cross_entropy(o, c, reduction="sum")), float((o.argmax(1) == c).sum()), float(q) * len(c), float(s) * len(c)]
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    net.train()
    return (r / len(x)).tolist()


def keep(share):
    t = test()
    save(net, f"nets/{a.out}/{share}.pt", test=t, cut=a.cut)
    print(f"{a.out} {share}   object task: loss {t[0]:.3f} right {t[1]:.3f}   colour task: loss {t[2]:.3f} right {t[3]:.3f}   {time.time() - start:.0f} s", flush=True)


steps = int(a.shows / a.batch)
marks = {int(round(float(m) * steps)): m for m in a.marks.split(",") if m}
if a.start:
    keep("0")
for k, (images, c) in enumerate(batches(), 1):
    for g in opt.param_groups:
        g["lr"] = rate(k, steps, a.lr)
    v = crop(images)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        middle = front(v)
        door = middle.detach().requires_grad_(True)  # the gradient that comes back through this door is all that the first blocks are told
        h = back(door)
        objects, colours = F.cross_entropy(net.head(h).float(), c, label_smoothing=0.1), colour(h, v)[0]
    if a.cut:
        scaler.scale(colours).backward(retain_graph=True)
        door.grad = None  # the colour task is not told to the first blocks
        scaler.scale(objects).backward()
    else:
        scaler.scale(objects + colours).backward()
    middle.backward(door.grad)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    scaler.step(opt)
    scaler.update()
    if k % 1000 == 0:
        print(f"{a.out} {k * a.batch / 1e6:.2f} million shown, loss {float(objects + colours):.3f}", flush=True)
    if k in marks:
        keep(marks[k])
    if k == steps:
        break
keep("1")
