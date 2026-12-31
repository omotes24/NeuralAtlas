"""The value of a component in every layer of public transformers (Section 6.5, Table 8, Appendix Q)

python scripts/23_value.py images              20 images of each of the 1,000 names from the validation part of ImageNet (Hugging Face: evanarlian/imagenet_1k_resized_256)
python scripts/23_value.py names [networks]    the 19 of the 61 transformers that give the 1,000 names;  loss: cross-entropy of their own output
python scripts/23_value.py texts [networks]    the 22 ViT-B of DataComp and CommonPool (pip install open_clip_torch);  loss: which of the 1,000 texts "a photo of a <name>." belongs to the image

value E = - dLoss / d ln(strength of the component in the output of the layer):  how much the loss falls when the component grows by a fixed share.
components   names: the means of the images of one name
             colour, texture, layout, outline: 40 classes each (unimodal/cues.py), the differences WITHIN one name, so that they are not correlated with the names
The component comes from one half of the images, the gradient from the other half, and the other way round.

reads   data/value_images.npy, data/value_labels.npz
writes  tables/value.npz: <network> = [layers, tokens (mean of the positions, class and register tokens), components, (value, standard error, strength)], <network>|right"""

import glob
import io
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.cues import CUES
from unimodal.names import AMOUNT, NAMED
from unimodal.networks import evenly

K, NAMES, OF_EACH, DEV = 40, 1000, 20, "cuda"
PARTS = ("names", *CUES)


def middle(data):
    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("RGB")
    k = 256 / min(im.size)
    if k != 1:
        im = im.resize([max(256, round(s * k)) for s in im.size], Image.BICUBIC)
    left, top = (im.size[0] - 256) // 2, (im.size[1] - 256) // 2
    return np.array(im.crop((left, top, left + 256, top + 256)))


def images():
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from sklearn.cluster import KMeans

    folder = snapshot_download("evanarlian/imagenet_1k_resized_256", repo_type="dataset", allow_patterns="*val*.parquet", local_dir="data/imagenet_val")
    x, y = [], []
    for f in sorted(glob.glob(f"{folder}/**/*.parquet", recursive=True)):
        t = pq.read_table(f, columns=["image", "label"])
        with Pool() as pool:
            x.append(np.stack(pool.map(middle, [q["bytes"] for q in t["image"].to_pylist()], chunksize=64)))
        y.append(np.array(t["label"]))
    x, y = np.concatenate(x), np.concatenate(y)
    r = np.random.default_rng(0)
    keep = np.sort(np.concatenate([r.permutation(np.flatnonzero(y == c))[:OF_EACH] for c in range(NAMES)]))
    x, labels = x[keep], {"names": y[keep]}
    for name, cue in CUES.items():
        with torch.no_grad():
            v = np.concatenate([cue(torch.from_numpy(x[i : i + 128]).to(DEV).permute(0, 3, 1, 2).float() / 127.5 - 1).float().cpu().numpy() for i in range(0, len(x), 128)]).astype(float)
        v -= v.mean(0)
        labels[name] = KMeans(K, n_init=4, random_state=0).fit(v / np.sqrt((v**2).sum(1).mean())).labels_
    np.save("data/value_images.npy", x)
    np.savez("data/value_labels.npz", **labels)


def within(v, y):
    """without the mean of the images of the same name"""
    size = torch.bincount(y, minlength=NAMES)[:, None].clamp(min=1)
    return v - (torch.zeros(NAMES, v.shape[1], device=v.device).index_add_(0, y, v) / size)[y]


def values(x, g, labels, half):
    """x, g: features of one layer and the gradients of the loss [images, p]  ->  value, standard error and strength of every component"""
    out, y = [], labels["names"]
    for part in PARTS:
        fall, strength = torch.zeros(len(x), device=x.device), 0
        for h in (0, 1):
            a, b = half == h, half != h
            if part == "names":
                m = torch.zeros(NAMES, x.shape[1], device=x.device).index_add_(0, y[a], x[a]) / torch.bincount(y[a], minlength=NAMES)[:, None]
                c = (m - m.mean(0))[y[b]]
            else:
                z = F.one_hot(labels[part], K).float()
                za, zb = within(z[a], y[a]), within(z[b], y[b])
                s = za.T @ za
                c = zb @ torch.linalg.solve(s + 1e-3 * s.diagonal().mean() * torch.eye(K, device=x.device), za.T @ within(x[a], y[a]))
            fall[b] = -(c * g[b]).sum(1)
            strength += float((c * (x[b] - x[b].mean(0))).sum(1).mean()) / 2
        out.append((float(fall.mean()), float(fall.std() / len(fall) ** 0.5), strength))
    return out


class Named:
    """a network of timm with its own output of 1,000 names"""

    def __init__(self, name):
        import timm

        self.net = timm.create_model(name, pretrained=True).to(DEV).eval().requires_grad_(False)
        c = timm.data.resolve_model_data_config(self.net)
        self.side, self.mean, self.std = c["input_size"][-1], c["mean"], c["std"]
        self.blocks = self.net.blocks

    def out(self, v):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            return self.net(v)


class Texts:
    """a CLIP of huggingface.co/laion:  similarity of the image with the texts of the 1,000 names"""

    def __init__(self, name):
        import open_clip

        self.net = open_clip.create_model_from_pretrained(f"hf-hub:laion/{name}")[0].to(DEV).eval().requires_grad_(False)
        words, names = open_clip.get_tokenizer(f"hf-hub:laion/{name}"), open_clip.IMAGENET_CLASSNAMES
        with torch.no_grad():
            texts = [self.net.encode_text(words([f"a photo of a {n}." for n in names[i : i + 100]]).to(DEV), normalize=True).float() for i in range(0, NAMES, 100)]
            self.texts = float(self.net.logit_scale.exp()) * torch.cat(texts)
        eye = self.net.visual
        self.side, self.mean, self.std = 224, eye.image_mean, eye.image_std
        self.blocks = eye.transformer.resblocks

    def out(self, v):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            h = self.net.encode_image(v)
        return F.normalize(h.float(), dim=-1) @ self.texts.T


def measure(net, x, labels, batch=50):
    use, got = evenly(len(net.blocks)), {}
    for l in use:

        def keep(module, inputs, out, l=l):
            out.retain_grad()
            got[l] = out

        net.blocks[l].register_forward_hook(keep)
    lab = {k: torch.tensor(v, device=DEV).long() for k, v in labels.items()}
    r, half = np.random.default_rng(1), np.zeros(len(x), int)
    for c in range(NAMES):
        i = r.permutation(np.flatnonzero(labels["names"] == c))
        half[i[len(i) // 2 :]] = 1
    half = torch.tensor(half, device=DEV)
    mean, std = (torch.tensor(q, device=DEV)[None, :, None, None] for q in (net.mean, net.std))
    feats, grads, right = {(l, t): [] for l in use for t in (0, 1)}, {(l, t): [] for l in use for t in (0, 1)}, 0
    for i in range(0, len(x), batch):
        v = torch.from_numpy(np.array(x[i : i + batch])).to(DEV).permute(0, 3, 1, 2).float() / 255
        if net.side != 256:
            v = F.interpolate(v, size=net.side, mode="bicubic", antialias=True).clamp(0, 1)
        y = lab["names"][i : i + batch]
        o = net.out(((v - mean) / std).requires_grad_(True)).float()
        F.cross_entropy(o, y, reduction="sum").backward()
        right += int((o.argmax(1) == y).sum())
        for l in use:
            q, g = got[l].detach().float(), got[l].grad.float()
            if q.ndim == 4:
                q, g = q.flatten(2).transpose(1, 2), g.flatten(2).transpose(1, 2)
            if q.shape[0] != len(y):
                q, g = q.transpose(0, 1), g.transpose(0, 1)
            first = q.shape[1] - int(q.shape[1] ** 0.5) ** 2  # class and register tokens stand in front
            feats[l, 0].append(q[:, first:].mean(1).half().cpu())  # a component of the mean lies on every position:  its gradient is the sum over the positions
            grads[l, 0].append(g[:, first:].sum(1).cpu())
            if first:
                feats[l, 1].append(q[:, :first].half().cpu())
                grads[l, 1].append(g[:, :first].cpu())
        got.clear()
    E = np.zeros((len(use), 2, len(PARTS), 3))
    for j, l in enumerate(use):
        E[j, 0] = values(torch.cat(feats[l, 0]).to(DEV).float(), torch.cat(grads[l, 0]).to(DEV), lab, half)
        if feats[l, 1]:
            q, g = torch.cat(feats[l, 1]).to(DEV).float(), torch.cat(grads[l, 1]).to(DEV)
            each = np.array([values(q[:, k], g[:, k], lab, half) for k in range(q.shape[1])])
            E[j, 1] = np.stack([each[..., 0].sum(0), np.sqrt((each[..., 1] ** 2).sum(0)), each[..., 2].sum(0)], -1)
    return E, right / len(x)


if __name__ == "__main__":
    if sys.argv[1] == "images":
        images()
        sys.exit()
    kind, all_ = (Named, NAMED) if sys.argv[1] == "names" else (Texts, tuple(AMOUNT))
    x, labels, path = np.load("data/value_images.npy", mmap_mode="r"), dict(np.load("data/value_labels.npz")), "tables/value.npz"
    os.makedirs("tables", exist_ok=True)
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for name in sys.argv[2:] or all_:
        out[name], out[f"{name}|right"] = measure(kind(name), x, labels)
        np.savez(path, **out)
        v, s = out[name][..., 0].sum(1), np.sqrt((out[name][..., 1] ** 2).sum(1))
        print(name, f"right answers {float(out[f'{name}|right']):.3f}   layers with a value above / below zero by two standard errors: " + "  ".join(f"{p} {(v[:, i] > 2 * s[:, i]).sum()} / {(v[:, i] < -2 * s[:, i]).sum()}" for i, p in enumerate(PARTS)) + f"   of {len(v)}", flush=True)
