"""The same transformer sees the same images, and only the question is changed (Section 6.4, Figure 7d, Table 19, Appendix M)

python scripts/21_questions_transformer.py names       the class of the image, one of 1,000
python scripts/21_questions_transformer.py pairs       which of the other 511 crops comes from the same image?  the colours of every crop are changed at random
python scripts/21_questions_transformer.py near        the same with crops that hardly differ and keep their colours
python scripts/21_questions_transformer.py colour      the mean colour of the crop (the colour task of Section 7)
python scripts/8_trajectories.py nets/ask_names/*.pt   the trajectories;  scripts/recompute.py compares the directions with the common way

reads   data/imagenet (scripts/5_imagenet.py)
writes  nets/ask_<question>/<share of the training>.pt: the network, and [loss, share of right answers] on images from which it has not learned
One training takes about 90 minutes and 9 GB on a card with 11 GB."""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.feed import batches, part
from unimodal.models import Net, save
from unimodal.tasks import Colour, crop, groups, rate

p = argparse.ArgumentParser()
p.add_argument("question", choices=("names", "pairs", "near", "colour"))
p.add_argument("--shows", type=float, default=5.12e6, help="number of images shown, repetitions included")
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--marks", default="0.1,0.5", help="shares of the training after which the network is saved")
p.add_argument("--files", type=int, default=63)
p.add_argument("--folder", default="data/imagenet")
a = p.parse_args()

dev, start, two = "cuda", time.time(), a.question in ("pairs", "near")
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
os.makedirs(f"nets/ask_{a.question}", exist_ok=True)

GREY = torch.tensor([0.299, 0.587, 0.114], device=dev)[None, :, None, None]
AXES = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)  # lightness and the plane of the hues


def change_colours(v):
    """brightness, contrast and saturation times 0.6 ... 1.4 and the hue turned by up to a tenth of the circle in four crops of five;  one crop in five without colours"""
    n = len(v)

    def u():
        return 0.6 + 0.8 * torch.rand(n, 1, 1, 1, device=dev)

    def grey(y):
        return (y * GREY).sum(1, keepdim=True)

    x = (v + 1) / 2
    y = (x * u()).clamp(0, 1)
    m = grey(y).mean((2, 3), keepdim=True)
    y = (m + (y - m) * u()).clamp(0, 1)
    g = grey(y)
    y = (g + (y - g) * u()).clamp(0, 1)
    t = 0.2 * math.pi * (2 * torch.rand(n, device=dev) - 1)
    turn = torch.zeros(n, 3, 3, device=dev)
    turn[:, 0, 0], turn[:, 1, 1], turn[:, 2, 2], turn[:, 1, 2], turn[:, 2, 1] = 1, t.cos(), t.cos(), -t.sin(), t.sin()
    y = torch.einsum("nij,njhw->nihw", torch.linalg.inv(AXES) @ turn @ AXES, y).clamp(0, 1)
    y = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.8, y, x)
    y = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.2, grey(y).expand_as(y), y)
    return y * 2 - 1


net = Net("transformer").to(dev, memory_format=torch.channels_last)
if a.question == "colour":
    first = torch.from_numpy(np.array(part(a.folder, 0)[0]))
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(5)
    borders = Colour.find_borders([crop(first[i : i + 512].to(dev)) for i in range(0, len(first) - 511, 512)])
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    answer = Colour(256, borders).to(dev)
else:
    answer = net.head if a.question == "names" else nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 128)).to(dev)
modules = (net,) if a.question == "names" else (net, answer)


def last(v, save_memory):
    """the features from which the question is answered;  blocks can be computed twice to save memory, which changes nothing else"""
    x = net.embed(v.to(memory_format=torch.channels_last))
    for i, b in enumerate(net.blocks):
        x = checkpoint(b, x, use_reentrant=False) if save_memory and i < (12 if two else 6) else b(x)
    return net.norm(x.mean((2, 3)))


def ask(images, c, save_memory=True):
    """loss and share of right answers"""
    if two:
        images = images[: a.batch // 2]
        v = torch.cat([change_colours(crop(images)) if a.question == "pairs" else crop(images, 0.8) for _ in range(2)])
        with torch.autocast(dev, dtype=torch.float16):
            z = answer(last(v, save_memory))
        z = F.normalize(z.float(), dim=1)
        o, y = (z @ z.T / 0.2).fill_diagonal_(-1e9), torch.arange(len(z), device=dev).roll(len(z) // 2)
        return F.cross_entropy(o, y), (o.argmax(1) == y).float().mean()
    v = crop(images)
    with torch.autocast(dev, dtype=torch.float16):
        h = last(v, save_memory)
        o = answer(h, v) if a.question == "colour" else answer(h).float()
    return o if a.question == "colour" else (F.cross_entropy(o, c, label_smoothing=0.1), (o.argmax(1) == c).float().mean())


@torch.no_grad()
def keep(share):
    x, y = part(a.folder, 63)  # never used for the training
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(1)
    r = [[float(q) for q in ask(torch.from_numpy(np.array(x[i : i + a.batch])).to(dev), y[i : i + a.batch].to(dev), False)] for i in range(0, len(x) - a.batch + 1, a.batch)]
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    t = np.mean(r, 0).tolist()
    save(net, f"nets/ask_{a.question}/{share}.pt", test=t)
    print(f"{a.question} {share}   loss {t[0]:.3f} right {t[1]:.3f}   {time.time() - start:.0f} s", flush=True)


opt, scaler = torch.optim.AdamW(groups(modules, a.wd), lr=a.lr), torch.amp.GradScaler(dev)
weights = [w for g in opt.param_groups for w in g["params"]]
steps = int(a.shows / a.batch)
marks = {int(round(float(m) * steps)): m for m in a.marks.split(",") if m}
keep("0")
for k, (images, c) in enumerate(batches(a.folder, a.files, a.batch, dev), 1):
    for g in opt.param_groups:
        g["lr"] = rate(k, steps, a.lr)
    opt.zero_grad(set_to_none=True)
    loss, _ = ask(images, c)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([w for w in weights if w.grad is not None], 1.0)
    scaler.step(opt)
    scaler.update()
    if k % 1000 == 0:
        print(f"{a.question} {k * a.batch / 1e6:.2f} million shown, loss {float(loss):.3f}", flush=True)
    if k in marks:
        keep(marks[k])
    if k == steps:
        break
keep("1")
