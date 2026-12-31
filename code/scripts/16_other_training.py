"""Transformers that were trained for detection, segmentation, depth, pose or reading (Section 4.6, Table 15, Appendix H):   python scripts/16_other_training.py <networks>

<networks>   other (all of unimodal/names.py) | <name of a network in the library transformers> ...

reads   data/ade.npy, data/ade_labels.npz (scripts/1_images.py), data/regions/ (scripts/13_region_labels.py)
writes  tables/other_training.npz: looks|<network> = ln d' of the five classifications of whole pictures, names|<network> = ln d' of the names of small regions, both [2 halves, at most 14 layers, pairs]

The resolution and the normalisation of the pictures are those of the settings of each network."""

import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import OTHER
from unimodal.networks import evenly, pictures
from unimodal.ratio import ratio, rho
from unimodal.regions import Moments, majority, quarters
from unimodal.separability import Separability

DEVICE, FOLDER = "cuda", "data/regions"
MODELS = (  # part of the name, class in transformers, the part that reads the picture, tokens in front of those of the picture (None: those of the picture are the last ones)
    ("yolos", "YolosForObjectDetection", "vit", 1),
    ("owlvit", "OwlViTForObjectDetection", "owlvit.vision_model", 1),
    ("owlv2", "Owlv2ForObjectDetection", "owlv2.vision_model", 1),
    ("sam-vit", "SamModel", "vision_encoder", 0),
    ("eomt", "EomtForUniversalSegmentation", "", None),
    ("dpt-beit", "DPTForDepthEstimation", "backbone", 1),
    ("dpt", "DPTForDepthEstimation", "dpt", 1),
    ("beit", "BeitForSemanticSegmentation", "beit", 1),
    ("Depth-Anything", "DepthAnythingForDepthEstimation", "backbone", 1),
    ("vitpose", "VitPoseForPoseEstimation", "backbone", 0),
    ("trocr", "VisionEncoderDecoderModel", "encoder", 1),
)


def weights(kind, name):
    import transformers

    kind = getattr(transformers, kind)
    try:
        return kind.from_pretrained(name)
    except Exception as e:  # a file of an older form:  only the numbers are read, no code of the file is run
        if "torch.load" not in str(e) and "safetensors" not in str(e):
            raise
        from huggingface_hub import hf_hub_download

        net = kind(transformers.AutoConfig.from_pretrained(name))
        net.load_state_dict(torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True), strict=False)
        return net


def settings(config):
    """height and width of the picture, and the side of a token"""
    c = next((v for k in ("vision_config", "backbone_config", "encoder") if (v := getattr(config, k, None)) is not None), config)
    side, patch = c.image_size, c.patch_size
    patch = patch[0] if isinstance(patch, (list, tuple)) else patch
    if isinstance(side, (list, tuple)):
        side = tuple(side) if "vitpose" in c.model_type else (min(side),) * 2  # the networks for the pose of people read pictures of 256 x 192 pixels
    else:
        side = (side, side)
    return *side, patch


class Reader:
    """the tokens of the picture in the layers of a network:  run(x)  ->  [layers, n, h * w, features]"""

    def __init__(self, name):
        from transformers import AutoImageProcessor

        _, kind, part, self.front = next(m for m in MODELS if m[0] in name)
        net = weights(kind, name).to(DEVICE).eval().requires_grad_(False)
        self.net, (self.high, self.wide, patch) = net.get_submodule(part), settings(net.config)
        self.h, self.w = self.high // patch, self.wide // patch
        blocks = max((m for m in self.net.modules() if isinstance(m, nn.ModuleList)), key=len)
        self.use, self.got = evenly(len(blocks)), {}
        for l in self.use:
            blocks[l].register_forward_hook(lambda m, i, o, l=l: self.got.__setitem__(l, self.tokens(o)))
        try:
            p = AutoImageProcessor.from_pretrained(name)
        except Exception:
            p = None
        self.mean, self.std = (torch.tensor(getattr(p, k, None) or d, device=DEVICE)[None, :, None, None] for k, d in (("image_mean", (0.485, 0.456, 0.406)), ("image_std", (0.229, 0.224, 0.225))))

    def tokens(self, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float()
        o = o.flatten(1, 2) if o.ndim == 4 else o
        n = self.h * self.w
        return o[:, -n:] if self.front is None else o[:, self.front : self.front + n]

    @torch.no_grad()
    def run(self, x):
        x = F.interpolate(x, size=(self.high, self.wide), mode="bicubic", antialias=True).clamp(0, 1)
        with torch.autocast(DEVICE, dtype=torch.float16):
            self.net(pixel_values=(x - self.mean) / self.std)
        return torch.stack([self.got[l] for l in self.use])


if __name__ == "__main__":
    x, maps, learn = np.load("data/ade.npy", mmap_mode="r"), np.load(f"{FOLDER}/ade_names.npy", mmap_mode="r"), np.load(f"{FOLDER}/ade_learn.npy")
    names = np.load(f"{FOLDER}/classes.npz")["names"]
    look = torch.full((65536,), len(names), device=DEVICE)
    look[torch.from_numpy(names.astype(np.int64)).to(DEVICE)] = torch.arange(len(names), device=DEVICE)
    part = np.full(len(x), -1)
    part[learn] = quarters(len(learn))
    measure = Separability({k: v.astype(int) for k, v in np.load("data/ade_labels.npz").items()}, device=DEVICE)
    os.makedirs("tables", exist_ok=True)
    path = "tables/other_training.npz"
    out = dict(np.load(path)) if os.path.exists(path) else {"ends": measure.ends}
    for name in [n for a in sys.argv[1:] for n in (OTHER if a == "other" else [a])]:
        if f"looks|{name}" in out:
            continue
        start, net, means, sums = time.time(), Reader(name), [], None
        batch = max(1, min(64, 9000 // (net.h * net.w)))
        for a in range(0, len(x), batch):
            z = net.run(pictures(x[a : a + batch], DEVICE))
            means.append(z.mean(2).transpose(0, 1).cpu())
            sums = sums or Moments(len(z), len(names), z.shape[3], device=DEVICE)
            p = torch.from_numpy(part[a : a + batch]).to(DEVICE)
            j = torch.nonzero(p >= 0)[:, 0]
            if len(j):
                kind = majority(look[torch.from_numpy(maps[a : a + batch].astype(np.int64)).to(DEVICE)[j]], net.h, net.w, len(names))
                sums.add(z[:, j].flatten(1, 2), kind.reshape(-1), p[j][:, None].expand(-1, net.h * net.w).reshape(-1))
        del net, z
        gc.collect()
        torch.cuda.empty_cache()
        kept = sums.kept()
        a, b = np.triu_indices(len(kept), 1)
        out[f"names|{name}"] = v = sums.table(kept[a], kept[b])
        del sums
        torch.cuda.empty_cache()
        means = torch.cat(means)
        out[f"looks|{name}"] = u = np.stack([measure(means[:, l].to(DEVICE)) for l in range(means.shape[1])], 1)
        np.savez(path, **out)
        r = ratio(v.astype(float), [slice(0, v.shape[2])], np.full(v.shape[2], 1 / v.shape[2]))["rho"]
        print(f"{name:46s} rho {rho(u.astype(float), measure.ends)[0]:.3f}   segmentation {r:.3f}   {time.time() - start:.0f} s", flush=True)
