"""The two tasks, and the random crops (Appendix K, O.2 and P).

object task   the class of the image
colour task   the mean colour of the crop on three axes (lightness, red - blue, green - violet), each in one of four equally frequent steps"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE = 112
AXES = torch.tensor([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.0, -0.5], [-0.25, 0.5, -0.25]])


def crop(x, least=0.25, side=SIDE):
    """x: uint8 [n, H, W, 3]  ->  random crops of at least this share of the area, mirrored at random, [n, 3, side, side] in [-1, 1]"""
    n, dev = len(x), x.device
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1

    def u(low, high):
        return torch.empty(n, device=dev).uniform_(low, high)

    area, shape = u(least, 1), torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * shape).sqrt().clamp(max=1), (area / shape).sqrt().clamp(max=1)
    cx, cy = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h)
    t = torch.zeros(n, 2, 3, device=dev)
    t[:, 0, 0], t[:, 1, 1] = w * torch.where(u(0, 1) < 0.5, -1.0, 1.0), h
    t[:, 0, 2], t[:, 1, 2] = cx, cy
    return F.grid_sample(x, F.affine_grid(t, (n, 3, side, side), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)


class Colour(nn.Module):
    """the output layer of the colour task;  borders: [3, 3] three borders on each of the three axes"""

    def __init__(self, d, borders):
        super().__init__()
        self.answer = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 12))
        self.register_buffer("axes", AXES.clone())
        self.register_buffer("borders", borders)

    @staticmethod
    def find_borders(crops):
        """crops: an iterable of crops  ->  the quartiles of the mean colour on every axis"""
        m = torch.cat([v.float().mean((2, 3)) for v in crops]) @ AXES.T.to(next(iter(crops)).device)
        return torch.quantile(m, torch.tensor([0.25, 0.5, 0.75], device=m.device), dim=0)

    def steps(self, v):
        return ((v.float().mean((2, 3)) @ self.axes.T)[None] > self.borders[:, None]).sum(0)

    def forward(self, h, v):
        """h: last features, v: the crops they come from  ->  loss (sum over the axes), share of right answers"""
        y, o = self.steps(v), self.answer(h).float().view(len(h), 3, 4)
        return sum(F.cross_entropy(o[:, i], y[:, i]) for i in range(3)), (o.argmax(2) == y).float().mean()


def rate(step, steps, highest, warm=0.05):
    """learning rate: rises over the first 5 % of the training, then falls along a cosine to 0"""
    return highest * min(1, step / (warm * steps + 1)) * 0.5 * (1 + math.cos(math.pi * step / steps))


def groups(modules, decay):
    """weight decay on matrices only"""
    p = [w for m in modules for w in m.parameters() if w.requires_grad]
    return [dict(params=[w for w in p if w.ndim > 1], weight_decay=decay), dict(params=[w for w in p if w.ndim <= 1], weight_decay=0.0)]
