"""A small one-stage detector on the tokens of one layer (Section 5.1, Appendix M.2), of the form of FCOS (Tian et al., 2019).

Every token is divided into 2 x 2 places.  For each place the head gives the scores of the 80 kinds, the distances to the four sides of the box, and how close the place is to the centre of the box."""

import contextlib
import io

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS, SIDE = 80, 256


class Head(nn.Module):
    """tokens [n, g * g, features]  ->  [n, 4 * g * g, 80 kinds + 4 logarithms of distances + 1]"""

    def __init__(self, features, width=256):
        def norm():
            return nn.Sequential(nn.GroupNorm(32, width), nn.GELU())

        super().__init__()
        self.first = nn.LayerNorm(features)
        self.narrow = nn.Conv2d(features, width, 1)
        self.twice = nn.ConvTranspose2d(width, width, 2, 2)
        self.body = nn.Sequential(norm(), nn.Conv2d(width, width, 3, padding=1), norm(), nn.Conv2d(width, width, 3, padding=1), norm())
        self.last = nn.Conv2d(width, KINDS + 5, 3, padding=1)
        nn.init.normal_(self.last.weight, std=0.01)
        nn.init.zeros_(self.last.bias)
        self.last.bias.data[:KINDS] = -4.6  # at the start, every score is 0.01

    def forward(self, x):
        g = round(x.shape[1] ** 0.5)
        x = self.first(x).transpose(1, 2).reshape(len(x), -1, g, g)
        return self.last(self.body(self.twice(self.narrow(x)))).flatten(2).transpose(1, 2).float()


def centres(g, device):
    """x and y of the centres of g * g places, in pixels"""
    c = (torch.arange(g, device=device) + 0.5) * SIDE / g
    return c[None].expand(g, g).reshape(-1), c[:, None].expand(g, g).reshape(-1)


def targets(boxes, n, g):
    """boxes [m, 7]: picture, kind, x0, y0, x1, y1, share of the box that is inside the square
    ->  the kind of every place [n, g * g] (80: none, -1: not used), and the distances to the four sides of the box in steps of the grid

    A box counts for the places at most one and a half steps from its centre, or for the nearest one.  The smallest box wins.  Boxes that are cut by more than half are not used."""
    d, step = boxes.device, SIDE / g
    kind, distance = torch.full((n, g * g), KINDS, device=d), torch.zeros(n, g * g, 4, device=d)
    if not len(boxes):
        return kind, distance
    (cx, cy), picture, whole = centres(g, d), boxes[:, 0].long(), boxes[:, 6] >= 0.5
    x0, y0, x1, y1 = (boxes[:, i : i + 1] for i in (2, 3, 4, 5))
    sides = torch.stack([cx[None] - x0, cy[None] - y0, x1 - cx[None], y1 - cy[None]], 2)
    inside, mx, my = sides.amin(2) > 0, (x0 + x1) / 2, (y0 + y1) / 2
    near = inside & ((cx[None] - mx).abs() < 1.5 * step) & ((cy[None] - my).abs() < 1.5 * step)
    empty = ~near.any(1)
    near[empty] = F.one_hot(((cx[None] - mx) ** 2 + (cy[None] - my) ** 2).argmin(1), g * g).bool()[empty]
    b, t = torch.nonzero(inside & ~whole[:, None], as_tuple=True)
    kind[picture[b], t] = -1
    near &= whole[:, None]
    size = torch.where(near, (x1 - x0) * (y1 - y0), torch.inf)
    least = torch.full((n, g * g), torch.inf, device=d).scatter_reduce(0, picture[:, None].expand(-1, g * g), size, "amin")
    b, t = torch.nonzero(near & (size == least[picture]), as_tuple=True)
    kind[picture[b], t] = boxes[b, 1].long()
    distance[picture[b], t] = sides[b, t].clamp_min(0.05 * step) / step
    return kind, distance


def loss(out, kind, distance):
    """focal loss of the kinds + generalised IoU of the boxes + cross-entropy of the closeness to the centre"""
    used, on = kind >= 0, (kind >= 0) & (kind < KINDS)
    number, right = on.sum().clamp_min(1), F.one_hot(kind.clamp(0, KINDS), KINDS + 1)[..., :KINDS].float()
    p = out[..., :KINDS].sigmoid()
    hit = p * right + (1 - p) * (1 - right)
    focal = (0.25 * right + 0.75 * (1 - right)) * (1 - hit) ** 2 * F.binary_cross_entropy_with_logits(out[..., :KINDS], right, reduction="none")

    a, b = out[..., KINDS : KINDS + 4][on].clamp(-6, 6).exp(), distance[on]
    small, large = torch.minimum(a, b), torch.maximum(a, b)
    both = (small[:, 0] + small[:, 2]) * (small[:, 1] + small[:, 3])
    either = (a[:, 0] + a[:, 2]) * (a[:, 1] + a[:, 3]) + (b[:, 0] + b[:, 2]) * (b[:, 1] + b[:, 3]) - both
    hull = (large[:, 0] + large[:, 2]) * (large[:, 1] + large[:, 3])
    apart = 1 - both / either + (hull - either) / hull
    close = torch.sqrt(torch.minimum(b[:, 0], b[:, 2]) / torch.maximum(b[:, 0], b[:, 2]) * (torch.minimum(b[:, 1], b[:, 3]) / torch.maximum(b[:, 1], b[:, 3])))
    return focal[used].sum() / number + (apart * close).sum() / close.sum().clamp_min(1e-6) + F.binary_cross_entropy_with_logits(out[..., KINDS + 4][on], close)


def found(out, most=1000):
    """the best pairs of a place and a kind of every picture  ->  [n, most, 6]: score, kind, x0, y0, x1, y1"""
    g = round(out.shape[1] ** 0.5)
    cx, cy = centres(g, out.device)
    score = (out[..., :KINDS].sigmoid() * out[..., KINDS + 4 :].sigmoid()).sqrt()
    d = out[..., KINDS : KINDS + 4].clamp(-6, 6).exp() * SIDE / g
    boxes = torch.stack([cx - d[..., 0], cy - d[..., 1], cx + d[..., 2], cy + d[..., 3]], 2).clamp(0, SIDE)
    best, at = score.flatten(1).topk(most, 1)
    row = torch.arange(len(out), device=out.device)[:, None].expand(-1, most)
    return torch.cat([best[..., None], (at % KINDS)[..., None].float(), boxes[row, at // KINDS]], 2)


def average_precision(job):
    """boxes [m, 7] as in targets(), and what found() gives for all pictures  ->  AP and AP50 of COCO on all pictures, on the even and on the odd ones"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torchvision.ops import batched_nms

    boxes, given = job
    n, rows = len(given), []
    torch.set_num_threads(1)
    for i, d in enumerate(given.float()):  # double boxes are taken out kind by kind;  the best hundred are left
        d = d[(d[:, 4] - d[:, 2] > 1) & (d[:, 5] - d[:, 3] > 1)]
        d = d[batched_nms(d[:, 2:], d[:, 0], d[:, 1], 0.6)[:100]].double().numpy()
        rows.append(np.column_stack([np.full(len(d), i), d[:, 2:4], d[:, 4:6] - d[:, 2:4], d[:, 0], d[:, 1]]))
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        things = [dict(id=i + 1, image_id=int(b[0]), category_id=int(b[1]), bbox=[b[2], b[3], b[4] - b[2], b[5] - b[3]], area=(b[4] - b[2]) * (b[5] - b[3]), iscrowd=int(b[6] < 0.5)) for i, b in enumerate(boxes.tolist())]
        truth.dataset = dict(images=[dict(id=i) for i in range(n)], categories=[dict(id=k) for k in range(KINDS)], annotations=things)
        truth.createIndex()
        given, out = truth.loadRes(np.concatenate(rows)), []
        for pictures in (range(n), range(0, n, 2), range(1, n, 2)):
            e = COCOeval(truth, given, "bbox")
            e.params.imgIds = list(pictures)
            e.evaluate()
            e.accumulate()
            e.summarize()
            out.append(e.stats[:2])
    return out
