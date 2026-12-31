"""A public transformer goes on learning, now the object task and the colour task;  the gradient of the colour task can be kept from the first blocks (Section 4.3, Appendix K)

python scripts/22_go_on.py --net vit_tiny_patch16_224.augreg_in21k --out vit_ti                         the gradient of both tasks reaches all blocks
python scripts/22_go_on.py --net vit_tiny_patch16_224.augreg_in21k --out vit_ti_cut9 --cut 9            the gradient of the colour task does not reach the patch embedding and the blocks 1-9
python scripts/22_go_on.py --net vit_tiny_patch16_224.augreg_in21k --out vit_ti_release9 --start nets/vit_ti_cut9.pt --shows 3.072e6 --rate 2.5e-4      from there on it reaches all blocks

reads   data/imagenet (scripts/5_imagenet.py), data/ade.npy, data/ade_labels.npz (scripts/1_images.py)
writes  nets/<out>.pt;  tables/go_on.npz: <out>|<share of the training> = ln d' [2 halves, 12 layers, pairs of classes], <out>|<share>|right = shares of right answers of the object task and of the colour task on images that were not learned, ends

The images have 128 pixels, those of ADE20K are brought to 128 pixels as well;  both are enlarged to the 224 pixels of the network (in the paper: ViT-Ti/16 and DeiT-Ti/16;  ViT-S/32 and CLIP ViT-B/32 saw images of 256 pixels).
The learning rate follows the rule of DeiT, 5e-4 for 512 images in a batch;  for CLIP ViT-B/32 (vit_base_patch32_clip_224.laion2b): --rate 3e-5."""

import argparse
import os
import sys
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.feed import batches, part
from unimodal.ratio import rho
from unimodal.separability import Separability
from unimodal.tasks import Colour, crop, groups, rate

p = argparse.ArgumentParser()
p.add_argument("--net", required=True, help="a transformer of timm with 12 blocks and 224 pixels")
p.add_argument("--out", required=True)
p.add_argument("--cut", type=int, default=0, help="the gradient of the colour task does not reach the first blocks up to this one")
p.add_argument("--start", help="go on from this network")
p.add_argument("--shows", type=float, default=10.24e6)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--rate", type=float, help="highest learning rate")
p.add_argument("--marks", default="0,0.1,0.25,0.5,1")
p.add_argument("--folder", default="data/imagenet")
a = p.parse_args()

dev, start, highest = "cuda", time.time(), a.rate or 5e-4 * a.batch / 512
torch.manual_seed(0)
os.makedirs("nets", exist_ok=True)
os.makedirs("tables", exist_ok=True)


class Net(nn.Module):
    """a public transformer with the output layers of the two tasks on the mean of the tokens of its last block"""

    def __init__(self, name, borders):
        super().__init__()
        self.eye = timm.create_model(name, pretrained=True, num_classes=0)
        c, d = timm.data.resolve_model_data_config(self.eye), self.eye.embed_dim
        assert len(self.eye.blocks) == 12 and c["input_size"][-1] == 224
        self.norm, self.head, self.colour = nn.LayerNorm(d), nn.Linear(d, 1000), Colour(d, borders)
        for k in ("mean", "std"):
            self.register_buffer(k, torch.tensor(c[k])[None, :, None, None])

    def embed(self, v):
        """v: images in -1 ... 1"""
        if v.shape[-1] != 224:
            v = F.interpolate(v, size=224, mode="bicubic", antialias=True).clamp(-1, 1)
        e = self.eye
        return e.norm_pre(e._pos_embed(e.patch_embed(((v + 1) / 2 - self.mean) / self.std)))

    def run(self, x, first, last):
        for block in self.eye.blocks[first:last]:
            x = block(x)
        return x

    def mean_of(self, x):
        return x[:, self.eye.num_prefix_tokens :].mean(1)


images0 = torch.from_numpy(np.array(part(a.folder, 0)[0]))
torch.manual_seed(5)
net = Net(a.net, Colour.find_borders([crop(images0[i : i + 512].to(dev), side=224) for i in range(0, len(images0) - 511, 512)])).to(dev)
if a.start:
    net.load_state_dict(torch.load(a.start, map_location=dev, weights_only=True))
new = torch.cuda.get_device_capability()[0] >= 8  # cards with bfloat16
half = torch.bfloat16 if new else torch.float16
opt, scaler = torch.optim.AdamW(groups((net,), 0.05), lr=highest), torch.amp.GradScaler("cuda", enabled=not new)
weights = [w for g in opt.param_groups for w in g["params"]]
ade, measure = np.load("data/ade.npy", mmap_mode="r"), Separability(dict(np.load("data/ade_labels.npz")), device=dev)


@torch.no_grad()
def look(share):
    net.eval()
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    (x, y), right, got = part(a.folder, 63), np.zeros(2), []
    with torch.autocast("cuda", dtype=half):
        for i in range(0, len(x), 256):
            v, c = torch.from_numpy(np.array(x[i : i + 256])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1, y[i : i + 256].to(dev)
            h = net.norm(net.mean_of(net.run(net.embed(v), 0, 12)))
            right += [float((net.head(h).argmax(1) == c).sum()), float(net.colour(h, v)[1]) * len(c)]
        for i in range(0, len(ade), 128):
            v = torch.from_numpy(np.array(ade[i : i + 128])).to(dev).permute(0, 3, 1, 2).float()
            v = net.embed(F.interpolate(v, size=128, mode="bicubic", antialias=True).clamp(0, 255) / 127.5 - 1)
            layers = []
            for block in net.eye.blocks:
                v = block(v)
                layers.append(net.mean_of(v).float())
            got.append(torch.stack(layers, 1))
    path = "tables/go_on.npz"
    out = dict(np.load(path)) if os.path.exists(path) else {}
    t = out[f"{a.out}|{share}"] = measure.trajectories(torch.cat(got))
    out[f"{a.out}|{share}|right"], out["ends"] = right / len(x), measure.ends
    np.savez(path, **out)
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    net.train()
    r, alone = rho(t.astype(float), measure.ends)
    colour = t.mean(0)[:, measure.ends[1] : measure.ends[2]].mean(1)
    print(f"{a.out} {share}   right: object task {right[0] / len(x):.3f}, colour task {right[1] / len(x):.3f}   rho {r:.3f}   " + "  ".join(f"{n} {q:.2f}" for n, q in zip(measure.names, alone)) + "   ln d' of colour " + " ".join(f"{q:.2f}" for q in colour) + f"   {time.time() - start:.0f} s", flush=True)


steps = int(a.shows / a.batch)
marks = {int(round(float(m) * steps)): m for m in a.marks.split(",")}
if 0 in marks:
    look(marks[0])
for k, (images, c) in enumerate(batches(a.folder, 63, a.batch, dev), 1):
    for g in opt.param_groups:
        g["lr"] = rate(k, steps, highest)
    v = crop(images, side=224)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=half):
        middle = net.run(net.embed(v), 0, a.cut)
        door = middle.detach().requires_grad_(True)  # the gradient that comes back through this door is all that the first blocks are told
        h = net.norm(net.mean_of(net.run(door, a.cut, 12)))
        objects, colours = F.cross_entropy(net.head(h).float(), c, label_smoothing=0.1), net.colour(h, v)[0]
    scaler.scale(colours).backward(retain_graph=True)
    if a.cut:
        door.grad = None
    scaler.scale(objects).backward()
    middle.backward(door.grad)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    scaler.step(opt)
    scaler.update()
    if k in marks:
        look(marks[k])
    if k == steps:
        break
torch.save(net.state_dict(), f"nets/{a.out}.pt")
