"""Four statistics of an image, computed from its pixels; no trained network is used (Appendix C).

    CUES[name](x)       x: images [n, 3, H, W] in [-1, 1]  ->  [n, D]

    colour    which colours, not where:                     shares of 5 x 5 x 5 colours
    texture   strength of the edges by size and direction, neither place nor colour;  halved while 7 pixels are left: 6 sizes for 256 pixels
    layout    where it is light and where it is dark, no colour:        12 x 12 grey tiles
    outline   directions of the edges at 4 x 4 places, neither colour nor contrast"""

import math

import torch
import torch.nn.functional as F


def grey(x):
    return (x * torch.tensor([0.299, 0.587, 0.114], device=x.device)[None, :, None, None]).sum(1, keepdim=True)


def edges(g, n=8):
    """strength of the gradient [N, 1, H, W], and the same sorted into n directions [N, n, H, W]"""
    a = F.pad(g, (1, 1, 0, 0), mode="reflect")
    b = F.pad(g, (0, 0, 1, 1), mode="reflect")
    a, b = (a[..., 2:] - a[..., :-2]) / 2, (b[..., 2:, :] - b[..., :-2, :]) / 2
    strength = (a * a + b * b).sqrt()
    direction = ((torch.atan2(b, a) % math.pi) / math.pi * n).floor().long() % n
    return strength, F.one_hot(direction[:, 0], n).permute(0, 3, 1, 2) * strength


def colour(x):
    q = ((x + 1) / 2 * 5).long().clamp(0, 4)
    k = (q[:, 0] * 25 + q[:, 1] * 5 + q[:, 2]).flatten(1)
    return torch.zeros(len(x), 125, device=x.device).scatter_add_(1, k, torch.ones_like(k, dtype=torch.float)).div(k.shape[1]).sqrt()


def layout(x):
    return F.adaptive_avg_pool2d(grey(x), 12).flatten(1)


def texture(x):
    g, out = grey(x), []
    while g.shape[-1] >= 7:
        s, d = edges(g)
        out += [d.square().mean((2, 3)), s.mean((2, 3)), s.square().square().mean((2, 3))]
        g = F.avg_pool2d(g, 2)
    return torch.log(torch.cat(out, 1) + 1e-6)


def outline(x):
    h = F.adaptive_avg_pool2d(edges(F.avg_pool2d(grey(x), 2))[1], 4)
    return (h / h.sum((1, 2, 3), keepdim=True).clamp_min(1e-6)).sqrt().flatten(1)


CUES = {"colour": colour, "texture": texture, "layout": layout, "outline": outline}
