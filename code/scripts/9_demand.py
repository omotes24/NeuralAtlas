"""The value of colour that reaches every block (Appendix O.2, Table 21):   python scripts/9_demand.py nets/cut6/0.5.pt ...

value at layer l = - < (m_g - m) . dLoss / dx_l >      the loss that is saved when the differences between the mean colours grow by a share
                                                       m_g: mean of x_l over the images of the class, m: over all images;  the means come from one half of the images, the gradients from the other
The blocks 1 ... cut receive the gradient of the object task alone, the later ones that of both tasks.
The output layer of the colour task is not kept with the networks:  it is taught again on the last features, which stay as they are.
reads   data/imagenet/x_00.npy, y_00.npy (images from which the network has learned)"""

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.models import load
from unimodal.tasks import Colour, crop

dev, N, B = "cuda", 7000, 250
X, Y = torch.from_numpy(np.array(np.load("data/imagenet/x_00.npy", mmap_mode="r")[:N])), torch.from_numpy(np.load("data/imagenet/y_00.npy")[:N].astype(np.int64)).to(dev)
for file in sys.argv[1:]:
    net, z = load(file, dev)
    net.eval().requires_grad_(False)
    torch.manual_seed(5)
    colour = Colour(256, Colour.find_borders([crop(X[i : i + B].to(dev)) for i in range(0, N, B)])).to(dev)
    torch.manual_seed(0)
    with torch.no_grad():
        bank = [(net.last(v), colour.steps(v)) for _ in range(12) for v in (crop(X[i : i + B].to(dev)) for i in range(0, N, B))]
    H, S = (torch.cat(b) for b in zip(*bank))
    opt, steps = torch.optim.AdamW(colour.answer.parameters(), lr=2e-3, weight_decay=0.05), 6000
    for k in range(steps):
        opt.param_groups[0]["lr"] = 1e-3 * (1 + math.cos(math.pi * k / steps))
        i = torch.randint(0, len(H), (2048,), device=dev)
        o = colour.answer(H[i]).view(-1, 3, 4)
        loss = sum(F.cross_entropy(o[:, c], S[i][:, c]) for c in range(3))
        opt.zero_grad()
        loss.backward()
        opt.step()
    colour.requires_grad_(False)
    torch.manual_seed(1)
    means, objects, colours, label = [], [], [], []
    for _ in range(6):
        for i in range(0, N, B):
            v = crop(X[i : i + B].to(dev))
            xs = [net.embed(v).requires_grad_(True)]
            for b in net.blocks:
                xs.append(b(xs[-1]))
            h, s = net.norm(xs[-1].mean((2, 3))), colour.steps(v)
            o = colour.answer(h).view(-1, 3, 4)
            for grads, value in ((objects, F.cross_entropy(net.head(h), Y[i : i + B], label_smoothing=0.1, reduction="sum")), (colours, sum(F.cross_entropy(o[:, c], s[:, c], reduction="sum") for c in range(3)))):
                grads.append(torch.stack([g.sum((2, 3)) for g in torch.autograd.grad(value, xs, retain_graph=True)], 1))
            means.append(torch.stack([x.detach().mean((2, 3)) for x in xs], 1))
            label.append(s)
    means, objects, colours, label = (torch.cat(v) for v in (means, objects, colours, label))
    half = torch.arange(len(means), device=dev) % N % 2
    demand = torch.zeros(2, 13, device=dev)
    for c in range(3):
        O = F.one_hot(label[:, c], 4).float()
        for a, b in ((half == 0, half == 1), (half == 1, half == 0)):
            count = O[a].sum(0)
            m = torch.einsum("ng,nlp->glp", O[a], means[a]) / count[:, None, None]
            m = m - (count[:, None, None] * m).sum(0) / count.sum()
            for t, g in enumerate((objects, colours)):
                demand[t] -= torch.einsum("ng,nlp,glp->l", O[b], g[b], m) / b.sum() / 6
    felt = [float(demand[0, l] + (demand[1, l] if l > z["cut"] else 0)) for l in range(13)]
    print(file, "  value of colour x 100, layers 1-12: " + " ".join(f"{100 * q:.2f}" for q in felt[1:]), flush=True)
