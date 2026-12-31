"""A finished network is taught to give the same last features with less weight (Appendix O.2)

python scripts/7_shrink.py --start nets/cut6/1.pt --out small6
python scripts/7_shrink.py --start nets/cut6/1.pt --out small6_fixed --fixed      the input embedding is not taught

The teacher is the network as it was, the student starts as its copy;  loss: squared distance of the last features, as a share of their variance;  the gradient reaches all blocks;  strong weight decay.
reads   data/other.npy: uint8 [n, 128, 128, 3], images that are not used to measure the separability (in the paper: 25,612 images of COCO and ImageNetV2)
writes  nets/<out>/1.pt"""

import argparse
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.models import load, save
from unimodal.tasks import crop, groups, rate

p = argparse.ArgumentParser()
p.add_argument("--start", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fixed", action="store_true")
p.add_argument("--wd", type=float, default=0.5)
p.add_argument("--shows", type=float, default=3e6)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--images", default="data/other.npy")
a = p.parse_args()

dev = "cuda"
images = torch.from_numpy(np.load(a.images)).to(dev)
net = load(a.start, dev)[0].to(memory_format=torch.channels_last)
teacher = copy.deepcopy(net).eval().requires_grad_(False)
net.head.requires_grad_(False)
if a.fixed:
    net.stem.requires_grad_(False)
torch.manual_seed(0)


def crops(n):
    return crop(images[torch.randint(0, len(images), (n,), device=dev)]).to(memory_format=torch.channels_last)


def squares(n):
    return float(sum((w.detach() ** 2).sum() for k, w in n.named_parameters() if w.ndim > 1 and k.startswith("blocks")))


with torch.no_grad():
    variance = float(torch.cat([teacher.last(crops(512)) for _ in range(20)]).var(0).sum())
opt, steps = torch.optim.AdamW(groups((net,), a.wd), lr=a.lr), int(a.shows / a.batch)
for k in range(1, steps + 1):
    for g in opt.param_groups:
        g["lr"] = rate(k, steps, a.lr)
    v = crops(a.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            wanted = teacher.last(v)
        given = net.last(v)
    loss = (given.float() - wanted.float()).pow(2).sum(1).mean() / variance
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([w for w in net.parameters() if w.requires_grad], 1.0)
    opt.step()
    if k % 500 == 0:
        print(f"{k} of {steps}   loss {float(loss):.4f}", flush=True)
with torch.no_grad():
    off = float(np.mean([float((net.last(v) - teacher.last(v)).pow(2).sum(1).mean()) / variance for v in (crops(512) for _ in range(10))]))
os.makedirs(f"nets/{a.out}", exist_ok=True)
save(net, f"nets/{a.out}/1.pt", off=off, squares=[squares(teacher), squares(net)])
print(f"{a.out}: the last features are off by {100 * off:.2f} % of their variance;  squares of the weights of the blocks {squares(teacher):.0f} -> {squares(net):.0f}")
