"""ln d' of small regions: one sample is one token of one block (Section 4.7, Appendix F)."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .separability import FLOOR

SIDE = 256  # pixels along a side of every picture


class Moments:
    """the sums from which ln d' of very many samples is computed, added up batch by batch

    layers, kinds, p    numbers of layers, classes and features
    like                another classification of the same samples, whose second moments are used

    The samples come in four parts, always by picture:  0 and 1 are the two parts of the first half, 2 and 3 of the second half."""

    def __init__(self, layers, kinds, p, like=None, device="cuda"):
        def new(*shape):
            return torch.zeros(*shape, dtype=torch.float64, device=device)

        self.kinds, self.own = kinds, like is None
        self.second = new(layers, 2, p, p) if like is None else like.second
        self.sums, self.count = new(layers, 4, kinds, p), new(4, kinds)

    def add(self, x, label, part):
        """x: features [layers, samples, p];  label: class of every sample, -1 for none;  part: 0 ... 3"""
        use = label >= 0
        x, half, j = x[:, use], part[use] // 2, part[use] * self.kinds + label[use]
        self.count.view(-1).index_add_(0, j, torch.ones(len(j), dtype=torch.float64, device=j.device))
        for l in range(len(x)):
            self.sums[l].view(4 * self.kinds, -1).index_add_(0, j, x[l].double())
            if self.own:
                for h in (0, 1):
                    y = x[l][half == h]
                    self.second[l, h] += (y.T @ y).double()

    def kept(self, least=1):
        """the classes with samples in all four parts"""
        return np.flatnonzero((self.count.cpu().numpy() >= least).all(0))

    def table(self, first, second):
        """ln d' of the pairs of classes (first[i], second[i])  ->  [2 halves, layers, pairs]
        as in separability.py: the difference of the means is taken once from each part of a half, so that the estimate is not biased"""
        out = np.zeros((2, len(self.sums), len(first)), np.float32)
        first, second = (torch.as_tensor(k, device=self.count.device).split(20000) for k in (first, second))
        for l in range(len(self.sums)):
            for h in (0, 1):
                n, within = self.count[2 * h : 2 * h + 2], self.second[l, h].clone()
                mean = self.sums[l, 2 * h : 2 * h + 2] / n.clamp_min(1)[..., None]
                for q in (0, 1):
                    within -= (mean[q] * n[q][:, None]).T @ mean[q]
                free = n.sum() - (n > 0).sum()
                within /= free
                std = within.diagonal().clamp_min(0).sqrt()
                good = std > 1e-6 * std.max()
                e, axes = torch.linalg.eigh(within[good][:, good] / std[good][:, None] / std[good])
                use = e > 1e-10 * e[-1]  # directions that are linear combinations of others are left out
                white = axes[:, use] / e[use].sqrt()
                a, b = ((mean[q][:, good] / std[good]) @ white for q in (0, 1))
                squared = torch.cat([((a[i] - a[j]) * (b[i] - b[j])).sum(1) for i, j in zip(first, second)])
                squared = squared * (free - white.shape[1] - 1) / free
                out[h, l] = 0.5 * np.log(np.maximum(squared.cpu().numpy(), FLOOR))
        return out


def quarters(pictures, seed=7):
    """the part of every picture: four parts of the same size, at random"""
    part = np.empty(pictures, int)
    part[np.random.default_rng(seed).permutation(pictures)] = np.arange(pictures) % 4
    return part


def token_of_pixel(n, h, w, device):
    """for every pixel of n pictures, the number of the token into which it falls;  h, w: tokens in a column and in a row"""
    q = torch.arange(SIDE, device=device)
    one = ((q * h // SIDE)[:, None] * w + (q * w // SIDE)[None]).reshape(1, -1)
    return (one + torch.arange(n, device=device)[:, None] * h * w).reshape(-1)


def majority(maps, h, w, kinds):
    """maps: the class of every pixel [n, SIDE, SIDE], `kinds` for none  ->  the class that covers more than half of a token [n, h * w], -1 for none"""
    n, d = len(maps), maps.device
    at = token_of_pixel(n, h, w, d) * (kinds + 1) + maps.reshape(-1)
    count = torch.zeros(n * h * w * (kinds + 1), device=d).index_add_(0, at, torch.ones(len(at), device=d)).view(n, h * w, kinds + 1)
    most, kind = count[..., :-1].max(2)
    return torch.where(2 * most > count.sum(2), kind, -1)


def means(maps, g):
    """maps [n, c, SIDE, SIDE]  ->  their means over the tokens [n, g * g, c]"""
    return F.adaptive_avg_pool2d(maps, g).flatten(2).transpose(1, 2)


def strokes(x, g, n=8):
    """how the strength of the edges is shared among eight directions, for every token;  x: pictures [n, 3, SIDE, SIDE] in 0 ... 1"""
    y = (x * torch.tensor([0.299, 0.587, 0.114], device=x.device)[None, :, None, None]).sum(1, keepdim=True)
    y = F.pad(y, (1, 1, 1, 1), mode="replicate")
    a, b = (y[..., 1:-1, 2:] - y[..., 1:-1, :-2])[:, 0], (y[..., 2:, 1:-1] - y[..., :-2, 1:-1])[:, 0]
    direction = (torch.atan2(b, a) % math.pi * n / math.pi).long().clamp(0, n - 1)
    s = means(F.one_hot(direction, n).permute(0, 3, 1, 2).float() * torch.sqrt(a**2 + b**2)[:, None], g)
    return (s / s.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()


def surfaces(depth, normal, g, device="cuda"):
    """depth in metres [n, SIDE, SIDE], 0 for unknown, and direction of the surface [n, SIDE, SIDE, 3], times 127, 0 for unknown
    ->  the mean logarithm of the depth [n, g * g] and the mean direction [n, g * g, 3] of every token, nan where half of it or more is unknown"""
    z = torch.from_numpy(np.array(depth).astype(np.float32)).to(device)
    v = torch.from_numpy(np.array(normal)).to(device).float().permute(0, 3, 1, 2) / 127
    seen, known = means((z > 0).float()[:, None], g)[..., 0], means((v.abs().sum(1, keepdim=True) > 0).float(), g)[..., 0]
    z = means(torch.where(z > 0, z.clamp_min(0.05).log(), 0.0)[:, None], g)[..., 0] / seen.clamp_min(1e-6)
    v = F.normalize(means(v, g) / known[..., None].clamp_min(1e-6), dim=2)
    return torch.where(seen > 0.5, z, torch.nan), torch.where((known > 0.5)[..., None], v, torch.nan)


def borders(objects, g):
    """objects: the number of the object at every pixel [n, SIDE, SIDE], 0 for none
    ->  for every token:  0 one object alone,  1 ... 4 the border of two objects in one of four directions,  -1 anything else"""
    n, d = len(objects), objects.device
    at, one = token_of_pixel(n, g, g, d) * 256 + objects.reshape(-1), torch.ones(n * SIDE * SIDE, device=d)
    q = torch.arange(SIDE, device=d).float()
    x, y = (v.expand(SIDE, SIDE).reshape(-1).repeat(n) for v in (q[None], q[:, None]))
    count, sx, sy = (torch.zeros(n * g * g * 256, device=d).index_add_(0, at, v).view(n * g * g, 256) for v in (one, x, y))
    most, k = count.topk(2, 1)
    size = count.sum(1)
    cx, cy = (torch.gather(v, 1, k) / most.clamp_min(1) for v in (sx, sy))  # the centres of the two largest objects
    turn = torch.round(torch.atan2(cy[:, 1] - cy[:, 0], cx[:, 1] - cx[:, 0]) / (math.pi / 4)).long() % 4 + 1
    kind = torch.where(most[:, 0] == size, 0, torch.where(most[:, 1] >= size / 4, turn, -1))
    unknown = (k[:, 0] == 0) | ((k[:, 1] == 0) & (most[:, 1] > 0))
    return torch.where(unknown, -1, kind)


def smallest_box(boxes, n, g, none=80):
    """boxes [m, 6]: picture, kind, x0, y0, x1, y1 in pixels
    ->  the kind of the smallest box around the centre of every token [n, g * g], and the distances from there to its four sides [n, g * g, 4] (1: a side of the picture)"""
    d = boxes.device
    c = (torch.arange(g, device=d) + 0.5) * SIDE / g
    cx, cy = c[None].expand(g, g).reshape(1, -1), c[:, None].expand(g, g).reshape(1, -1)
    kind, distance = torch.full((n, g * g), none, device=d), torch.zeros(n, g * g, 4, device=d)
    if len(boxes):
        picture, x0, y0, x1, y1 = boxes[:, 0].long(), *(boxes[:, i : i + 1] for i in (2, 3, 4, 5))
        hit = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
        size = torch.where(hit, (x1 - x0) * (y1 - y0), torch.inf)
        least = torch.full((n, g * g), torch.inf, device=d).scatter_reduce(0, picture[:, None].expand(-1, g * g), size, "amin")
        b, t = torch.nonzero(hit & (size == least[picture]), as_tuple=True)
        kind[picture[b], t] = boxes[b, 1].long()
        distance[picture[b], t] = torch.stack([cx[0, t] - x0[b, 0], cy[0, t] - y0[b, 0], x1[b, 0] - cx[0, t], y1[b, 0] - cy[0, t]], 1) / SIDE
    return kind, distance


def inside(boxes, g):
    """weights with which the tokens inside every box are averaged [m, g * g];  the nearest token if a box holds no centre"""
    c = (torch.arange(g, device=boxes.device) + 0.5) * SIDE / g
    along = []
    for lo, hi in ((boxes[:, 2], boxes[:, 4]), (boxes[:, 3], boxes[:, 5])):
        w = ((c[None] > lo[:, None]) & (c[None] < hi[:, None])).float()
        near = F.one_hot(((lo + hi) / 2 * g / SIDE).long().clamp(0, g - 1), g).float()
        along.append(torch.where(w.sum(1, keepdim=True) > 0, w, near))
    w = (along[1][:, :, None] * along[0][:, None, :]).flatten(1)
    return w / w.sum(1, keepdim=True)


def k_means(x, k=40, steps=60, sphere=False):
    """k centres of the rows of x;  sphere: they stay unit vectors"""
    rng = torch.Generator(device=x.device).manual_seed(0)
    c = x[torch.randint(len(x), (1,), generator=rng, device=x.device)]
    for _ in range(k - 1):
        c = torch.cat([c, x[torch.multinomial(torch.cdist(x, c).amin(1) ** 2, 1, generator=rng)]])
    for _ in range(steps):
        a = torch.cdist(x, c).argmin(1)
        c = torch.zeros_like(c).index_add_(0, a, x) / torch.bincount(a, minlength=k).clamp_min(1)[:, None]
        if sphere:
            c = F.normalize(c, dim=1)
    return c
