"""Where the colours are in a transformer that went on learning (Appendix Q):   python scripts/24_class_token.py --net <network in timm> [--state nets/<out>.pt of scripts/22_go_on.py] --out <name>

writes  tables/class_token.npz: <name>|positions, <name>|class, <name>|both = ln d' [2 halves, 12 layers, pairs of classes of ADE20K] from the mean of the position tokens, from the class token, from both together;  ends
        with --state also <name>|value = [layers, tokens (positions, class), loss (object task, colour task), (value of the mean colour, standard error)] on images that were not learned
reads   data/ade.npy, data/ade_labels.npz (scripts/1_images.py), data/imagenet (scripts/5_imagenet.py)"""

import argparse
import os
import sys

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.feed import part
from unimodal.ratio import rho
from unimodal.separability import Separability
from unimodal.tasks import Colour

p = argparse.ArgumentParser()
p.add_argument("--net", required=True)
p.add_argument("--state")
p.add_argument("--out", required=True)
p.add_argument("--folder", default="data/imagenet")
a = p.parse_args()

DEV = "cuda"
net = timm.create_model(a.net, pretrained=a.state is None, num_classes=0)
c, state = timm.data.resolve_model_data_config(net), None
if a.state:
    state = torch.load(a.state, map_location="cpu", weights_only=True)
    net.load_state_dict({k[4:]: v.float() for k, v in state.items() if k.startswith("eye.")})
net = net.to(DEV).eval().requires_grad_(False)
first, (mean, std) = net.num_prefix_tokens, (torch.tensor(c[k], device=DEV)[None, :, None, None] for k in ("mean", "std"))


def layers(v):
    """v: images of 224 pixels in 0 ... 1  ->  the output of every block"""
    x, out = net.norm_pre(net._pos_embed(net.patch_embed((v - mean) / std))).requires_grad_(state is not None), []
    for block in net.blocks:
        x = block(x)
        out.append(x)
    return out


def enlarged(x):
    return F.interpolate(x.to(DEV).permute(0, 3, 1, 2).float() / 255, size=224, mode="bicubic", antialias=True).clamp(0, 1)


path = "tables/class_token.npz"
os.makedirs("tables", exist_ok=True)
out = dict(np.load(path)) if os.path.exists(path) else {}
ade, measure = np.load("data/ade.npy", mmap_mode="r"), Separability(dict(np.load("data/ade_labels.npz")), device=DEV)
out["ends"], positions, token = measure.ends, [], []
with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16):
    for i in range(0, len(ade), 128):
        small = F.interpolate(torch.from_numpy(np.array(ade[i : i + 128])).permute(0, 3, 1, 2).float(), size=128, mode="bicubic", antialias=True).clamp(0, 255).permute(0, 2, 3, 1)
        h = layers(enlarged(small))
        positions.append(torch.stack([q[:, first:].float().mean(1) for q in h], 1).cpu())
        token.append(torch.stack([q[:, 0].float() for q in h], 1).cpu())
positions, token = torch.cat(positions), torch.cat(token)
for name, x in (("positions", positions), ("class", token), ("both", torch.cat([positions, token], 2))):
    v = out[f"{a.out}|{name}"] = np.stack([measure(x[:, l].to(DEV)) for l in range(x.shape[1])], 1)
    r, alone = rho(v.astype(float), measure.ends)
    print(f"{a.out} {name:9s} rho {r:.2f}   " + "  ".join(f"{n} {q:.2f}" for n, q in zip(measure.names, alone)) + "   ln d' of colour " + " ".join(f"{q:.2f}" for q in v.mean(0)[:, measure.ends[1] : measure.ends[2]].mean(1)), flush=True)

if state:
    d, (images, y) = net.embed_dim, part(a.folder, 63)
    norm, head, colour = nn.LayerNorm(d), nn.Linear(d, 1000), Colour(d, state["colour.borders"].float())
    for module, prefix in ((norm, "norm."), (head, "head."), (colour, "colour.")):
        module.load_state_dict({k[len(prefix) :]: v.float() if v.is_floating_point() else v for k, v in state.items() if k.startswith(prefix)})
        module.to(DEV).requires_grad_(False)
    n = len(images) // 100 * 100
    x, g, steps = [[[], []] for _ in net.blocks], [[[[], []], [[], []]] for _ in net.blocks], []
    for i in range(0, n, 100):
        v, t = enlarged(torch.from_numpy(np.array(images[i : i + 100]))), y[i : i + 100].to(DEV)
        with torch.autocast(DEV, dtype=torch.float16):
            h = layers(v)
            for q in h:
                q.retain_grad()
            last = norm(h[-1][:, first:].mean(1)).float()
        losses = F.cross_entropy(head(last), t, label_smoothing=0.1, reduction="sum"), colour(last, 2 * v - 1)[0] * len(t)
        for j, loss in enumerate(losses):
            for q in h:
                q.grad = None
            loss.backward(retain_graph=j == 0)
            for l, q in enumerate(h):
                g[l][0][j].append(q.grad[:, first:].float().sum(1).cpu())
                g[l][1][j].append(q.grad[:, 0].float().cpu())
        for l, q in enumerate(h):
            x[l][0].append(q.detach()[:, first:].float().mean(1).cpu())
            x[l][1].append(q.detach()[:, 0].float().cpu())
        steps.append(colour.steps(2 * v - 1).cpu())
    steps, half = torch.cat(steps), torch.from_numpy(np.random.default_rng(0).permutation(n) % 2)

    def value(f, gradient, label):
        """fall of the loss when the differences between the means of the classes grow by a fixed share;  means from one half of the images, gradients from the other"""
        fall = torch.zeros(n)
        for s in (0, 1):
            one, other = half == s, half != s
            m = torch.stack([f[one & (label == k)].mean(0) for k in range(4)]) - f[one].mean(0)
            fall[other] = -(m[label[other]] * gradient[other]).sum(1)
        return fall

    E = np.zeros((len(net.blocks), 2, 2, 2))
    for l in range(len(net.blocks)):
        for k in (0, 1):
            f = torch.cat(x[l][k])
            for j in (0, 1):
                q = sum(value(f, torch.cat(g[l][k][j]), steps[:, i]) for i in range(3)) / 3
                E[l, k, j] = float(q.mean()), float(q.std()) / n**0.5
    out[f"{a.out}|value"] = E
    for j, loss in enumerate(("object task", "colour task")):
        print(f"{a.out} value of the mean colour for the loss of the {loss}, thousandths:  position tokens " + " ".join(f"{1000 * q:.1f}" for q in E[:, 0, j, 0]) + "   class token " + " ".join(f"{1000 * q:.1f}" for q in E[:, 1, j, 0]), flush=True)
np.savez(path, **out)
