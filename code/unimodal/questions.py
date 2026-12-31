"""One network, the same images, and different questions (Section 6.4, Appendix M).

names           the class of the image, one of 1,000
mixed_100       the 1,000 classes are thrown into 100 groups at random
noisy_50        the class, but half of the images get a class drawn at random
random_1000     a number drawn at random for every image
meaning_1000    1,000 groups of images with similar features of DINOv2 (k-means);  10 and 10000 in the same way
looks_1000      1,000 groups of images with similar pixels (k-means of the images at 16 x 16 pixels)
teacher         which of the 256 images of the batch is it, when DINOv2 describes them?
self            which of the other 511 crops comes from the same image?  the colours of every crop are changed at random
self_near       the same with crops that hardly differ and keep their colours
turn            by how many quarter turns is the image rotated?
side            which of the 9 ninths of the image is shown?
tint            which of 1,000 tints lies on the image?
blur            which of 8 blurs?"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tasks import SIDE, crop


class Block(nn.Module):
    """two convolutions 3 x 3 and a residual connection;  the last normalisation starts at 0, so that the block starts by adding nothing"""

    def __init__(self, i, o, step):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(i, o, 3, step, 1, bias=False), nn.BatchNorm2d(o)
        self.c2, self.n2 = nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)
        self.past = nn.Identity() if step == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, step, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.n2(self.c2(F.relu(self.n1(self.c1(x))))) + self.past(x))


class ResNet18(nn.Module):
    features = 512

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1))
        self.blocks = nn.ModuleList([Block(i, o, step) for i, o, step in ((64, 64, 1), (64, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1), (256, 512, 2), (512, 512, 1))])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for b in self.blocks:
            nn.init.zeros_(b.n2.weight)

    def layers(self, x):
        """the spatial means of the outputs of the 8 blocks"""
        out, x = [], self.stem(x)
        for b in self.blocks:
            x = b(x)
            out.append(x.mean((2, 3)))
        return out


def change_colours(x):
    """brightness, contrast and saturation times 0.6 ... 1.4, one crop in five without colours"""
    n, dev = len(x), x.device

    def u(low, high):
        return torch.empty(n, 1, 1, 1, device=dev).uniform_(low, high)

    x = (x + 1) / 2 * u(0.6, 1.4)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.6, 1.4) + m
    grey = (x * torch.tensor([0.299, 0.587, 0.114], device=dev)[None, :, None, None]).sum(1, keepdim=True)
    s = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.2, torch.zeros(1, device=dev), u(0.6, 1.4))
    return ((x - grey) * s + grey).clamp(0, 1) * 2 - 1


def ninth(x, place):
    """a crop of 36 % of the width and the height in the middle of one of the 9 ninths, moved a little at random"""
    n, dev = len(x), x.device
    t = torch.zeros(n, 2, 3, device=dev)
    t[:, 0, 0] = t[:, 1, 1] = 0.36
    t[:, 0, 2] = (place % 3 - 1) * 0.6 + torch.empty(n, device=dev).uniform_(-0.04, 0.04)
    t[:, 1, 2] = (place // 3 - 1) * 0.6 + torch.empty(n, device=dev).uniform_(-0.04, 0.04)
    return F.grid_sample(x.permute(0, 3, 1, 2).float() / 127.5 - 1, F.affine_grid(t, (n, 3, SIDE, SIDE), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)


def blurred(x, strength):
    """strength 0: as it is;  1 ... 7: a Gaussian of 0.35 * 1.4^strength pixels"""
    out = x.clone()
    for k in range(1, 8):
        i = torch.nonzero(strength == k)[:, 0]
        if len(i):
            s = 0.35 * 1.4**k
            r = int(3 * s + 1)
            g = torch.exp(-(torch.arange(-r, r + 1, device=x.device).float() ** 2) / 2 / s**2)
            w = (g / g.sum()).expand(3, 1, -1)
            out[i] = F.conv2d(F.conv2d(F.pad(x[i], (r, r, r, r), mode="reflect"), w[:, :, None], groups=3), w[..., None], groups=3)
    return out


def turned(x, quarters):
    out = x.clone()
    for k in (1, 2, 3):
        out[quarters == k] = torch.rot90(x[quarters == k], k, (2, 3))
    return out


class Question(nn.Module):
    """view(images, their numbers)  ->  what the network sees, the right answers;   forward(last features, right answers)  ->  loss, share of right answers

    told    the answers that do not depend on the view: the class or group of every image, or for `teacher` the features of DINOv2 of every image"""

    def __init__(self, name, told=None):
        super().__init__()
        self.name, d = name, ResNet18.features
        self.pair = name.startswith("self")
        if told is not None:
            self.register_buffer("told", F.normalize(told.float() - told.float().mean(0), dim=1) if name == "teacher" else told.long())
        number = dict(tint=1000, turn=4, blur=8, side=9).get(name) or (128 if self.pair else self.told.shape[1] if name == "teacher" else int(self.told.max()) + 1)
        self.number = number
        self.head = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU(), nn.Linear(d, number)) if self.pair else nn.Linear(d, number)
        if name == "tint":
            self.register_buffer("tints", torch.rand(1000, 6, generator=torch.Generator().manual_seed(2)) * 0.6 - 0.3)

    def view(self, x, i):
        if self.name == "self":
            return torch.cat([change_colours(crop(x, 0.2)), change_colours(crop(x, 0.2))]), None
        if self.name == "self_near":
            return torch.cat([crop(x, 0.8), crop(x, 0.8)]), None
        if hasattr(self, "told"):
            return crop(x), self.told[i]
        c = torch.randint(0, self.number, (len(x),), device=x.device)
        if self.name == "side":
            return ninth(x, c), c
        if self.name == "turn":
            return turned(crop(x), c), c
        if self.name == "blur":
            return blurred(crop(x), c), c
        return crop(x) * (1 + self.tints[c, :3])[:, :, None, None] + self.tints[c, 3:][:, :, None, None], c

    def forward(self, h, c):
        o = self.head(h).float()
        if self.pair:  # the other crop of the same image among all other crops
            z = F.normalize(o, dim=1)
            o, c = (z @ z.T / 0.2).fill_diagonal_(-1e4), torch.arange(len(z), device=z.device).roll(len(z) // 2)
        elif self.name == "teacher":
            o, c = F.normalize(o, dim=1) @ c.T / 0.1, torch.arange(len(o), device=o.device)
        return F.cross_entropy(o, c), (o.argmax(1) == c).float().mean()
