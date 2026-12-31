"""Numerical check of Theorem 1, of Equation 7 (Section 4.3, Appendix I.1) and of Proposition 2 (Appendix I.3):   python scripts/19_equal_factors.py      (numpy only, about ten seconds)

A linear residual network  x_l = x_{l-1} + A_l x_{l-1}  of 6 components.  All blocks start at 0.  Gradient descent changes the shares of the components in the last layer into wanted shares.
1  at every moment all blocks multiply a component by the same factor, and the shares of the layers follow Equation 7
2  networks with other numbers of blocks lie on the same way
3  when the blocks learn at different speeds, they still go nearly the same way
4  when the loss depends equally on the strengths in all layers, the layers slow down:  place = x + x (1 - x)"""

import numpy as np

FIRST = np.array([3.0, 2.0, 1.5, 1.0, 0.5, 0.25])  # strengths of the components in the input
WANTED = np.array([0.02, 0.05, 0.13, 0.2, 0.25, 0.35])  # shares of the components in the last layer


def shares(strengths):
    return strengths**2 / (strengths**2).sum(1, keepdims=True)


def train(blocks, decay, speed, steps, moments):
    """all entries of the matrices A_l learn;  loss: cross-entropy between the wanted shares and the shares of the last layer  ->  strengths [layers, components] at some moments"""
    A, out = np.zeros((blocks, 6, 6)), []
    for step in range(steps + 1):
        x = [np.diag(FIRST)]
        for a in A:
            x.append(x[-1] + a @ x[-1])
        if step in moments:
            out.append(np.array([np.diag(q) for q in x]))
        d = 2 * x[-1] / (x[-1] ** 2).sum()
        d[np.diag_indices(6)] -= 2 * WANTED / np.diag(x[-1])
        g = np.zeros_like(A)
        for l in reversed(range(blocks)):
            g[l] = d @ x[l].T
            d = d + A[l].T @ d
        A -= speed * (g + decay * A)
    return out


def at_different_speeds(blocks, seed, steps=40000):
    """the speeds differ by up to 16 times  ->  distance of the farthest layer from the straight way, its length is 1"""
    speed = np.exp(np.log(4) * np.random.default_rng(seed).uniform(-1, 1, blocks))
    factor = np.ones((blocks, 6))
    for _ in range(steps):
        last = FIRST * factor.prod(0)
        factor += 0.004 * min(1, 12 / blocks) * (speed / speed.mean())[:, None] * 2 * (WANTED - last**2 / (last**2).sum()) / factor
    v = np.log(shares(np.cumprod(np.concatenate([FIRST[None], factor]), 0)))
    v = v - v.mean(1, keepdims=True)
    along = v[-1] - v[0]
    off = v - v[0] - ((v - v[0]) @ along / (along @ along))[:, None] * along
    return np.sqrt((off**2).mean(1)).max() / np.sqrt((along**2).mean())


def equal_worth(blocks, total=1.0, steps=2000):
    """the strength of every layer is worth the same;  the factors follow the gradient flow until ln(strength) in the last layer has changed by about `total`  ->  largest distance of the places of the layers from x + x (1 - x)"""
    worth = np.array([1.0, 0.6, 0.2, -0.3, -0.7, -1.0])
    value = np.arange(blocks, 0, -1.0)
    value, change = value / value.sum(), np.zeros((blocks, 6))
    for _ in range(steps):
        change = change + total / steps * value[:, None] * worth / (1 + change)
    gone = np.vstack([np.zeros(6), np.cumsum(np.log(1 + change), 0)])
    x = np.linspace(0, 1, blocks + 1)[:, None]
    return abs(gone / gone[-1] - (x + x * (1 - x))).max()


last = {}
for blocks, decay, speed, steps in ((4, 0, 0.004, 20000), (12, 0, 0.002, 20000), (12, 0.01, 0.002, 20000), (24, 0, 0.001, 40000)):
    spread, off = 0, 0
    for c in train(blocks, decay, speed, steps, (steps // 50, steps // 5, steps)):
        p, s = shares(c), np.linspace(0, 1, blocks + 1)[:, None]
        said = p[0] ** (1 - s) * p[-1] ** s
        spread, off = max(spread, np.ptp(c[1:] / c[:-1], 0).max()), max(off, abs(np.log(p) - np.log(said / said.sum(1, keepdims=True))).max())
    last[blocks, decay] = np.log(p)
    print(f"{blocks:3d} blocks, weight decay {decay:4}:  largest difference between the factors of two blocks {spread:.0e},  from Equation 7 {off:.0e}", flush=True)
s = np.linspace(0, 1, 13)
for blocks in (4, 24):
    there = np.linspace(0, 1, blocks + 1)
    fine, few = (last[24, 0], last[12, 0]) if blocks == 24 else (last[12, 0], last[4, 0])
    at = np.linspace(0, 1, len(few))
    print(f"{blocks:3d} and 12 blocks: ln share at the same place differs by at most {max(abs(np.interp(at, np.linspace(0, 1, len(fine)), fine[:, a]) - few[:, a]).max() for a in range(6)):.3f}")
for blocks in (12, 24):
    print(f"{blocks:3d} blocks that learn at different speeds: at most {100 * max(at_different_speeds(blocks, seed) for seed in range(5)):.1f} % of the length of the way beside it", flush=True)
for blocks in (12, 48, 200):
    print(f"{blocks:3d} blocks, every layer is worth the same: places at most {equal_worth(blocks):.3f} from x + x (1 - x)", flush=True)
