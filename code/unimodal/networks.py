"""The features of the layers of a public network (Appendix D and E).

A layer is the output of one block;  its features are the means of the channels over the positions, class tokens are not used.
All weights come from timm (Hugging Face)."""

import numpy as np
import torch
import torch.nn.functional as F

from .names import AMOUNT


def evenly(layers, most=14):
    """all layers, or 14 at equal distances from the first to the last"""
    return np.unique(np.linspace(0, layers - 1, min(most, layers)).round().astype(int)).tolist()


def smaller(name):
    """networks that were trained with pictures of more than 260 pixels are measured with 224 (timm resizes the position embedding;  it cannot do so for CaiT)"""
    import timm

    return name not in AMOUNT and "cait" not in name and timm.get_pretrained_cfg(name).input_size[-1] > 260


def build(name):
    """a network of timm by its name, or the vision part of a CLIP of huggingface.co/laion (names.AMOUNT)"""
    import timm

    if name not in AMOUNT:
        return timm.create_model(name, pretrained=True, **({"img_size": 224} if smaller(name) else {}))
    from huggingface_hub import list_repo_files

    repo = f"laion/{name}"
    files = list_repo_files(repo)
    file = next((f for f in files if f.endswith("model.safetensors")), None) or next(f for f in files if f.endswith("pytorch_model.bin"))
    like = f"vit_base_patch{16 if 'B-16' in name else 32}_clip_224.openai"
    return timm.create_model(like, pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(hf_hub_id=repo, hf_hub_filename=file, url="", file=None, custom_load=False))


class Layers:
    """the features of the layers of a public network

    most    at most this many layers, at equal distances;  all layers if None"""

    def __init__(self, name, most=None, device="cuda"):
        import timm

        half = any(k in name for k in ("7b", "3b", "enormous"))
        self.net = build(name).to(torch.bfloat16 if half else torch.float32).to(device).eval().requires_grad_(False)
        c = timm.data.resolve_model_data_config(self.net)
        self.device, self.kind = device, torch.bfloat16 if half else torch.float32
        self.side = 224 if smaller(name) else c["input_size"][-1]
        self.mean, self.std = (torch.tensor(q, device=device)[None, :, None, None] for q in (c["mean"], c["std"]))
        self.first = getattr(self.net, "num_prefix_tokens", 0)
        self.number = len(self.net.blocks)
        self.use = list(range(self.number)) if most is None else evenly(self.number, most)
        self.got = {}
        for l in self.use:
            self.net.blocks[l].register_forward_hook(lambda m, i, o, l=l: self.got.__setitem__(l, self.pool(o)))

    def pool(self, o):
        o = o[1] if isinstance(o, tuple) else o  # TNT: the second output holds the tokens of the patches
        return o[:, self.first :].float().mean(1) if o.ndim == 3 else o.float().mean((2, 3))

    @torch.no_grad()
    def run(self, x):
        """x: pictures [n, 3, H, W] in 0 ... 1  ->  the features of every layer"""
        if x.shape[-1] != self.side:
            x = F.interpolate(x, size=self.side, mode="bicubic", antialias=True).clamp(0, 1)
        with torch.autocast(self.device, dtype=torch.bfloat16):
            self.net.forward_features(((x - self.mean) / self.std).to(self.kind))
        return [self.got[l] for l in self.use]

    def __call__(self, images, batch=128):
        """images: uint8 [n, H, W, 3] (an array or a memory map)  ->  [n, layers, features]"""
        return torch.cat([torch.stack(self.run(pictures(images[i : i + batch], self.device)), 1) for i in range(0, len(images), batch)])


class Tokens(Layers):
    """the tokens of the layers of a public network:  run(x)  ->  [layers, n, g * g, features]"""

    def pool(self, o):
        g = int(o.shape[1] ** 0.5)  # class and register tokens stand in front of the tokens of the picture
        return o[:, o.shape[1] - g * g :].float()

    def run(self, x):
        return torch.stack(super().run(x))


def pictures(images, device):
    """uint8 [n, H, W, 3]  ->  [n, 3, H, W] in 0 ... 1"""
    return torch.from_numpy(np.array(images)).to(device).permute(0, 3, 1, 2).float() / 255
