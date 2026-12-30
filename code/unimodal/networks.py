"""The features of the layers of a public network (Appendix D).

A layer is the output of one block;  its features are the means of the channels over the positions, class tokens are not used.
All weights come from timm (Hugging Face)."""

import numpy as np
import torch
import torch.nn.functional as F


def evenly(layers, most=14):
    """all layers, or 14 at equal distances from the first to the last"""
    return np.unique(np.linspace(0, layers - 1, min(most, layers)).round().astype(int)).tolist()


class Layers:
    """the features of the layers of a public network

    most    at most this many layers, at equal distances;  all layers if None"""

    def __init__(self, name, most=None, device="cuda"):
        import timm

        half = any(k in name for k in ("7b", "3b", "enormous"))
        self.net = timm.create_model(name, pretrained=True, **({"img_size": 224} if "dinov2" in name else {})).to(torch.bfloat16 if half else torch.float32).to(device).eval().requires_grad_(False)
        c = timm.data.resolve_model_data_config(self.net)
        self.device, self.kind = device, torch.bfloat16 if half else torch.float32
        self.side = 224 if "dinov2" in name else c["input_size"][-1]
        self.mean, self.std = (torch.tensor(q, device=device)[None, :, None, None] for q in (c["mean"], c["std"]))
        self.first = getattr(self.net, "num_prefix_tokens", 0)
        self.number = len(self.net.blocks)
        self.use = list(range(self.number)) if most is None else evenly(self.number, most)
        self.got = {}
        for l in self.use:
            self.net.blocks[l].register_forward_hook(lambda m, i, o, l=l: self.got.__setitem__(l, self.pool(o)))

    def pool(self, o):
        return o[:, self.first :].float().mean(1) if o.ndim == 3 else o.float().mean((2, 3))

    @torch.no_grad()
    def __call__(self, images, batch=128):
        """images: uint8 [n, H, W, 3] (an array or a memory map)  ->  [n, layers, features]"""
        out = []
        for i in range(0, len(images), batch):
            y = torch.from_numpy(np.array(images[i : i + batch])).to(self.device).permute(0, 3, 1, 2).float() / 255
            if y.shape[-1] != self.side:
                y = F.interpolate(y, size=self.side, mode="bicubic", antialias=True).clamp(0, 1)
            with torch.autocast(self.device, dtype=torch.bfloat16):
                self.net.forward_features(((y - self.mean) / self.std).to(self.kind))
            out.append(torch.stack([self.got[l] for l in self.use], 1))
        return torch.cat(out)
