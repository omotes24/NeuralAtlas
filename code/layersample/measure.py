"""What is measured in a layer or in a sample (Section 3, Appendix C)."""

import numpy as np
import torch

from . import PICTURES

FLOOR = 0.05  # d'^2 below this is not told apart from 0


class Groups:
    """groups of pictures: a label for every picture, -1 for none;  groups with fewer than `least` pictures are left out"""

    def __init__(self, labels, least=20, device="cpu"):
        count = np.bincount(labels[labels >= 0])
        kinds = np.where(count >= least)[0]
        self.number, self.pairs = len(kinds), np.triu_indices(len(kinds), 1)
        self.order = torch.tensor(np.concatenate([np.where(labels == k)[0] for k in kinds]), device=device)
        size = [int(count[k]) for k in kinds]
        self.label = torch.repeat_interleave(torch.arange(self.number), torch.tensor(size)).to(device)
        half = torch.cat([torch.arange(n) % 2 for n in size]).to(device)
        self.halves = [torch.where(half == h)[0] for h in (0, 1)]

    def __call__(self, x):
        """x: features [pictures, p]  ->  ln d' of all pairs, share of right answers

        d'^2: the difference of the means is taken from each half once, so that its error has mean 0;
        right answers: means of one half, linear discriminant analysis, the pictures of the other half"""
        x = x[self.order].double()
        free, p = len(x) - 2 * self.number, x.shape[1]
        within, means = x.T @ x, []
        for q in self.halves:
            total = torch.zeros(self.number, p, dtype=x.dtype, device=x.device).index_add_(0, self.label[q], x[q])
            count = torch.bincount(self.label[q], minlength=self.number)[:, None]
            means.append(total / count)
            within -= (means[-1] * count).T @ means[-1]
        L = torch.linalg.cholesky(within / free)
        weights = [torch.cholesky_solve(m.T, L) for m in means]
        c = means[0] @ weights[1]
        d = c.diagonal()
        squared = (d[:, None] + d[None] - c - c.T) * (free - p - 1) / free
        right = 0
        for h, w in enumerate(weights):
            other = self.halves[1 - h]
            right += int((x[other] @ w - (means[h].T * w).sum(0) / 2).argmax(1).eq(self.label[other]).sum())
        return 0.5 * np.log(np.maximum(squared.cpu().numpy()[self.pairs], FLOOR)), right / len(x)


def groupings(device="cpu"):
    """the kinds of places (COCO: the kind of thing that covers most of the picture) and the four looks (scripts/1_pictures.py)"""
    return {name: Groups(labels, device=device) for name, labels in np.load(f"data/{PICTURES}_groups.npz").items()}


def white(x):
    """features with mean 0 and covariance 1, in the directions that vary"""
    x = x.float()
    values, vectors = torch.linalg.eigh((x.T @ x).double() / len(x))
    keep = values > 1e-6 * values[-1]
    return x @ (vectors[:, keep] / values[keep].sqrt()).float()


def alike(a, b):
    """how alike two layers are (Equation 7);  a, b: white features;  the overlap that is due to chance is taken out"""
    n, p, q = len(a), a.shape[1], b.shape[1]
    return (float(((a.T @ b) / n).square().sum()) - p * q / n) / (p * q) ** 0.5


class Properties:
    """share of every property that is read linearly;  the covariances come from two halves of the pictures, so that nothing is read by chance
    y: values [pictures, properties], mean 0 and variance 1"""

    def __init__(self, y, device="cpu"):
        self.y = torch.as_tensor(y, device=device).double()
        mixed = np.random.default_rng(5).permutation(len(y))
        self.halves = [torch.tensor(np.sort(mixed[h::2]), device=device) for h in (0, 1)]

    def __call__(self, x):
        x = x.double()
        L = torch.linalg.cholesky(x.T @ x / len(x) + 1e-9 * torch.eye(x.shape[1], dtype=x.dtype, device=x.device))
        a, b = (x[h].T @ self.y[h] / len(h) for h in self.halves)
        return (a * torch.cholesky_solve(b, L)).sum(0).cpu().numpy()
