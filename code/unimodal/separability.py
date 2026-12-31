"""d' of all pairs of classes in one layer (Section 3.1, Appendix A)."""

import numpy as np
import torch

FLOOR = 0.05  # d'^2 below this is not told apart from 0


class Classes:
    """one classification of the images: a label for every image, -1 for none;  classes with fewer than `least` images are left out"""

    def __init__(self, labels, least=2, device="cpu"):
        count = np.bincount(labels[labels >= 0])
        kinds = np.where(count >= least)[0]
        self.number, self.pairs = len(kinds), np.triu_indices(len(kinds), 1)
        self.order = torch.tensor(np.concatenate([np.where(labels == k)[0] for k in kinds]), device=device)
        size = [int(count[k]) for k in kinds]
        self.label = torch.repeat_interleave(torch.arange(self.number), torch.tensor(size)).to(device)
        part = torch.cat([torch.arange(n) % 2 for n in size]).to(device)
        self.parts = [torch.where(part == h)[0] for h in (0, 1)]

    def __call__(self, x):
        """x: features [images, p]  ->  ln d' of all pairs
        the difference of the means is taken once from each part of the images, so that the estimate of d'^2 is not biased (Equation 8)"""
        x = x[self.order].double()
        free, p = len(x) - 2 * self.number, x.shape[1]
        within, means = x.T @ x, []
        for q in self.parts:
            total = torch.zeros(self.number, p, dtype=x.dtype, device=x.device).index_add_(0, self.label[q], x[q])
            count = torch.bincount(self.label[q], minlength=self.number)[:, None]
            means.append(total / count)
            within -= (means[-1] * count).T @ means[-1]
        c = means[0] @ torch.cholesky_solve(means[1].T, torch.linalg.cholesky(within / free))
        d = c.diagonal()
        squared = (d[:, None] + d[None] - c - c.T) * (free - p - 1) / free
        return 0.5 * np.log(np.maximum(squared.cpu().numpy()[self.pairs], FLOOR))


def independent(x, order):
    """the features that are left when those that are linear combinations of the others over these images are taken out one by one"""
    y = x[order].double()
    y = y - y.mean(0)
    C, keep = y.T @ y / len(y), torch.arange(x.shape[1], device=x.device)
    while True:
        e = torch.linalg.eigvalsh(C[keep][:, keep])
        if e[0] > 1e-10 * e[-1]:
            return x[:, keep]
        v = torch.linalg.eigh(C[keep][:, keep])[1][:, 0]
        keep = keep[torch.arange(len(keep), device=x.device) != int(v.abs().argmax())]


class Separability:
    """ln d' of all pairs of classes on two halves of the images without a common image

    labels   {classification: label of every image, -1 for none};  the images are halved inside the classes of the first one
    ends     the pairs of classification i are the columns ends[i] ... ends[i + 1] - 1"""

    def __init__(self, labels, device="cpu", least=40, seed=7):
        self.names = list(labels)
        first = labels[self.names[0]]
        rng, half = np.random.default_rng(seed), np.zeros(len(first), int)
        for k in np.unique(first):
            i = rng.permutation(np.flatnonzero(first == k))
            half[i[len(i) // 2 :]] = 1
        kept = {n: [k for k in np.unique(y[y >= 0]) if min((y[half == 0] == k).sum(), (y[half == 1] == k).sum()) >= least] for n, y in labels.items()}
        self.halves = [{n: Classes(np.where((half == h) & np.isin(y, kept[n]), y, -1), device=device) for n, y in labels.items()} for h in (0, 1)]
        number = [c.number for c in self.halves[0].values()]
        self.ends = np.cumsum([0] + [n * (n - 1) // 2 for n in number])

    def __call__(self, x):
        """x: features of one layer [images, p]  ->  [2 halves, pairs]"""
        x = x[:, x.std(0) > 1e-6 * x.std(0).max()]
        out = []
        for half in self.halves:
            few = independent(x, half[self.names[0]].order)
            all_ = independent(x, half[self.names[1]].order) if len(self.names) > 1 else few
            out.append(np.concatenate([c(few if n == self.names[0] else all_) for n, c in half.items()]))
        return np.array(out, np.float32)

    def trajectories(self, layers):
        """layers: features [images, layers, p]  ->  [2 halves, layers, pairs]"""
        return np.stack([self(layers[:, l]) for l in range(layers.shape[1])], 1)
