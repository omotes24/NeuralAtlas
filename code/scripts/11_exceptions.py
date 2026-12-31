"""Where the trajectories are not unimodal (Section 6, Appendix O)

python scripts/11_exceptions.py elevation                   the elevation of a toy, with and without the input embedding, in the eleven transformers of Section 3.4
python scripts/11_exceptions.py imagegpt                    ImageGPT, which predicts the pixels one after the other
python scripts/11_exceptions.py stage <network> ...         networks with stages, e.g. convnextv2_base.fcmae and convnextv2_base.fcmae_ft_in22k_in1k: the stage with the most blocks

writes  tables/exceptions.npz"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import ELEVEN
from unimodal.networks import Layers, evenly
from unimodal.ratio import ratio, rho
from unimodal.separability import Separability

dev = "cuda"
os.makedirs("tables", exist_ok=True)
path = "tables/exceptions.npz"
out = dict(np.load(path)) if os.path.exists(path) else {}


def elevation():
    label = np.load("data/vtab/smallnorb_label_elevation.npz")
    x = np.concatenate([np.load(f"data/vtab/smallnorb_label_elevation_{p}.npy") for p in ("train", "test")])
    measure = Separability({"elevation": np.concatenate([label["train"], label["test"]])}, device=dev)
    for name in ELEVEN:
        layers, first = Layers(name), []
        layers.net.blocks[0].register_forward_pre_hook(lambda m, i: first.append(layers.pool(i[0])))
        all_ = layers(x)
        given = torch.cat(first)[:, None]  # the input embedding
        t = {"whole": measure.trajectories(all_), "written": measure.trajectories(all_ - given)}
        out.update({f"elevation|{name}|{k}": v for k, v in t.items()})
        r = {}
        for k, v in t.items():
            n = v.shape[2]
            r[k] = ratio(v.astype(float), [slice(0, n)], np.full(n, 1 / n))["rho"]
        print(f"{name:44s} rho of the elevation {r['whole']:.2f}, without the input embedding {r['written']:.2f}", flush=True)


def ade():
    return np.load("data/ade.npy", mmap_mode="r"), Separability(dict(np.load("data/ade_labels.npz")), device=dev)


def tell(name, v, measure):
    out[name] = v
    r, alone = rho(v.astype(float), measure.ends)
    print(f"{name:44s} rho {r:.3f}   " + "  ".join(f"{n} {q:.2f}" for n, q in zip(measure.names, alone)), flush=True)


def imagegpt():
    from huggingface_hub import hf_hub_download
    from transformers import ImageGPTModel

    x, measure = ade()
    for size, batch in (("small", 64), ("medium", 32), ("large", 16)):
        repo = f"openai/imagegpt-{size}"
        net = ImageGPTModel.from_pretrained(repo).to(dev).eval()
        colours = torch.tensor(np.array(json.load(open(hf_hub_download(repo, "preprocessor_config.json")))["clusters"], np.float32), device=dev)
        use, got, all_ = evenly(net.config.n_layer), {}, []
        for l in use:
            net.h[l].register_forward_hook(lambda m, i, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float().mean(1)))
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for i in range(0, len(x), batch):
                y = torch.from_numpy(np.array(x[i : i + batch])).to(dev).permute(0, 3, 1, 2).float()
                y = (F.interpolate(y, size=32, mode="bilinear", antialias=True) / 127.5 - 1).permute(0, 2, 3, 1).reshape(len(y), -1, 3)
                ids = torch.stack([torch.cdist(q[None].float(), colours[None])[0].argmin(1) for q in y])  # every pixel becomes one of 512 colours
                net(input_ids=torch.cat([torch.full((len(ids), 1), net.config.vocab_size - 1, device=dev), ids[:, :-1]], 1), use_cache=False)
                all_.append(torch.stack([got[l] for l in use], 1))
        tell(f"imagegpt-{size}", measure.trajectories(torch.cat(all_)), measure)


def longest_stage(net):
    best = []
    for n in ("stages", "layers", "blocks", "layer1", "layer2", "layer3", "layer4"):
        m = getattr(net, n, None)
        for s in [m] if n[-1].isdigit() else (m or []):
            b = list(getattr(s, "blocks", s)) if hasattr(s, "blocks") or isinstance(s, torch.nn.Sequential) else []
            best = b if len(b) > len(best) else best
    return best


def stage(names):
    """the features of these networks are the means of the 2 x 2 quarters of the image side by side"""
    import timm

    x, measure = ade()
    for name in names:
        net = timm.create_model(name, pretrained=True).to(dev).eval()
        c = timm.data.resolve_model_data_config(net)
        side, (mean, std) = c["input_size"][-1], (torch.tensor(q, device=dev)[None, :, None, None] for q in (c["mean"], c["std"]))
        blocks, got, all_ = longest_stage(net), {}, []

        def hook(l):
            def f(m, i, o):
                o = (o[0] if isinstance(o, tuple) else o).float()
                o = o.permute(0, 3, 1, 2) if o.shape[1] == o.shape[2] != o.shape[3] else o  # channels last
                got[l] = F.adaptive_avg_pool2d(o, 2).flatten(1)

            return f

        hooks = [b.register_forward_hook(hook(l)) for l, b in enumerate(blocks)]
        with torch.no_grad():
            net.forward_features(torch.zeros(2, 3, side, side, device=dev))
        width = [got[l].shape[1] for l in range(len(blocks))]
        same = [l for l in range(len(blocks)) if width[l] == width[-1]]
        use = [same[i] for i in evenly(len(same))]
        for l, h in enumerate(hooks):
            if l not in use:
                h.remove()
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for i in range(0, len(x), 128):
                y = torch.from_numpy(np.array(x[i : i + 128])).to(dev).permute(0, 3, 1, 2).float() / 255
                net.forward_features((F.interpolate(y, size=side, mode="bicubic", antialias=True).clamp(0, 1) - mean) / std)
                all_.append(torch.stack([got[l] for l in use], 1))
        tell(name, measure.trajectories(torch.cat(all_)), measure)


{"elevation": elevation, "imagegpt": imagegpt, "stage": lambda: stage(sys.argv[2:])}[sys.argv[1]]()
np.savez(path, **out)
