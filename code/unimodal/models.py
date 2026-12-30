"""The networks that are trained here: 12 blocks, 256 features in every layer, residual connections (Section 6, Appendix F).

    conv          x + W2 gelu(W1 norm(depthwise 7 x 7 x))
    transformer   x + attention(norm x), then x + W2 gelu(W1 norm x)

The linear map that writes the residual starts at 0, so that every block starts by adding nothing."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.see, self.norm = nn.Conv2d(d, d, 7, 1, 3, groups=d), nn.LayerNorm(d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(self.see(x).permute(0, 2, 3, 1))))).permute(0, 3, 1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.heads = heads
        self.n1, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.up, self.down = nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        for m in (self.out, self.down):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        b, d, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.n1(t)).reshape(b, h * w, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        t = t + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, d))
        t = t + self.down(F.gelu(self.up(self.n2(t))))
        return t.transpose(1, 2).reshape(b, d, h, w)


class Net(nn.Module):
    def __init__(self, kind="conv", d=256, blocks=12, classes=1000):
        super().__init__()
        self.kind, self.stem = kind, nn.Conv2d(3, d, 8, 8)
        self.blocks = nn.ModuleList([{"conv": ConvBlock, "transformer": TransformerBlock}[kind](d) for _ in range(blocks)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, classes)
        if kind == "transformer":
            self.place = nn.Parameter(torch.randn(1, d, 14, 14) * 0.02)

    def embed(self, x):
        x = self.stem(x)
        if self.kind == "transformer":
            same = x.shape[-1] == self.place.shape[-1]
            x = x + (self.place if same else F.interpolate(self.place.float(), size=x.shape[2:], mode="bicubic", align_corners=False).to(x.dtype))
        return x

    def layers(self, x):
        """the input embedding and the output of every block"""
        out = [self.embed(x)]
        for b in self.blocks:
            out.append(b(out[-1]))
        return out

    def last(self, x):
        """the features from which the tasks are solved: spatial mean of the last layer, normalised"""
        return self.norm(self.layers(x)[-1].mean((2, 3)))


def save(net, path, **more):
    torch.save(dict(net={k: v.detach().half().cpu() for k, v in net.state_dict().items()}, kind=net.kind, **more), path)


def load(path, device="cpu"):
    z = torch.load(path, map_location="cpu", weights_only=True)
    w = {k: v.float() for k, v in z["net"].items()}
    net = Net(z["kind"], w["stem.weight"].shape[0], 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks.")), w["head.weight"].shape[0])
    net.load_state_dict(w)
    return net.to(device), z
