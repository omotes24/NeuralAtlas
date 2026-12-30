"""Responses of fixed filters to an image (Section 6.3, Appendix K).  Nothing is learned and nothing is fitted."""

import math

import torch
import torch.nn.functional as F

SIZES, PLACES = 6, 64  # the image is halved five times;  every map has 64 x 64 places


def bank(side=11, wave=4.0, octave=1.0, aspect=0.5):
    """18 filters: Gabor filters of 8 orientations and 2 phases (wavelength 4 pixels, one octave), centre against surround, and the spot itself"""
    s = wave / math.pi * math.sqrt(math.log(2) / 2) * (2**octave + 1) / (2**octave - 1)
    u = (torch.arange(side) - side // 2).float()
    y, x = torch.meshgrid(u, u, indexing="ij")
    out = []
    for k in range(8):
        a = math.pi * k / 8
        along, across = x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)
        window = torch.exp(-(along**2 + (aspect * across) ** 2) / (2 * s**2))
        for phase in (0.0, math.pi / 2):
            g = window * torch.cos(2 * math.pi * along / wave + phase)
            g = g - window * (g.sum() / window.sum())
            out.append(g / g.norm())
    r2 = x**2 + y**2
    spot, wide = torch.exp(-r2 / (2 * s**2)), torch.exp(-r2 / (2 * (1.6 * s) ** 2))
    d = spot / spot.sum() - wide / wide.sum()
    return torch.stack([*out, d / d.norm(), spot / spot.norm()])[:, None]


class Eye:
    """values(images) -> 648 numbers at each of 64 x 64 places: the responses to brightness, red - green and blue - yellow, standardized over all images and divided by their root mean square at the place"""

    def __init__(self, device="cuda"):
        self.filters = bank().to(device)
        axes = torch.tensor([[1, 1, 1], [1, -1, 0], [-0.5, -0.5, 1]], device=device)  # brightness, red - green, blue - yellow
        self.axes = axes / axes.norm(dim=1, keepdim=True)
        self.number = SIZES * len(self.axes) * len(self.filters) * 2
        self.mean = self.sd = None

    def maps(self, images):
        """images: [n, 256, 256, 3], bytes  ->  [n, places, 648]"""
        x = images.permute(0, 3, 1, 2).float() / 127.5 - 1
        n, y, out = len(x), torch.einsum("bchw,ac->bahw", x, self.axes), []
        for _ in range(SIZES):
            h = y.reshape(n * len(self.axes), 1, *y.shape[2:])
            r = F.conv2d(F.pad(h, (5, 5, 5, 5), mode="reflect" if h.shape[-1] > 5 else "replicate"), self.filters).reshape(n, len(self.axes) * len(self.filters), *y.shape[2:])
            r = torch.cat([r.clamp(min=0), (-r).clamp(min=0)], 1)  # positive and negative responses are separate maps
            k = r.shape[-1]
            out.append(F.avg_pool2d(r, k // PLACES) if k > PLACES else F.interpolate(r, size=PLACES, mode="nearest") if k < PLACES else r)
            y = F.avg_pool2d(y, 2)
        return torch.cat(out, 1).flatten(2).transpose(1, 2)

    def standardize(self, batches):
        """mean and standard deviation of every map over the places of the given images"""
        a = b = n = 0
        for images in batches:
            r = self.maps(images).reshape(-1, self.number).double()
            a, b, n = a + r.sum(0), b + (r**2).sum(0), n + len(r)
        self.mean, self.sd = (a / n).float(), (b / n - (a / n) ** 2).clamp(min=0).sqrt().float().clamp(min=1e-6)

    def values(self, images):
        z = (self.maps(images) - self.mean) / self.sd
        return z / ((z**2).mean(2, keepdim=True) + 1e-6).sqrt()
