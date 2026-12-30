"""Numerical check of Properties 1 and 2 and of Theorem 2 (Section 6, Appendix J), and the smallest example (Figure 6):   python scripts/10_theorem.py

x_l = x_{l-1} + V_l phi(U_l x_{l-1}),  loss + lam / 2 (|U|^2 + |V|^2).   For every orthogonal projection P, along the gradient flow:
    write   1/2 d|P V_l|^2 / dt = - < P (x_l - x_{l-1}) . d_l >       - lam |P V_l|^2        d_l: gradient of the loss with respect to x_l
    read    1/2 d|U_l P|^2 / dt = - < P x_{l-1} . (d_{l-1} - d_l) >   - lam |U_l P|^2
Both sides are computed independently of each other.  Runs on a CPU in about a minute."""

import math

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)  # the matrices are small
WIDTH, HIDDEN, BLOCKS, EXAMPLES, TOKENS = 8, 16, 5, 64, 4


def matrix(rows, columns, size):
    return torch.nn.Parameter(torch.randn(rows, columns) * size)


def network(kind, size):
    """blocks (U, V) of two layers, or of self-attention and two layers in turn"""
    attention = [kind == "attention" and l % 2 == 0 for l in range(BLOCKS)]
    return [(matrix(3 * WIDTH, WIDTH, size), matrix(WIDTH, WIDTH, size)) if t else (matrix(HIDDEN, WIDTH, size), matrix(WIDTH, HIDDEN, size)) for t in attention]


def phi(z):
    """no weights: tanh, or the attention that follows from queries, keys and values"""
    if z.shape[-1] == 3 * WIDTH:
        q, k, v = z.split(WIDTH, -1)
        return torch.softmax(q @ k.transpose(1, 2) / WIDTH**0.5, -1) @ v
    return torch.tanh(z)


def forward(blocks, head, x, y):
    xs = [x.clone().requires_grad_(True)]
    for U, V in blocks:
        xs.append(xs[-1] + phi(xs[-1] @ U.T) @ V.T)
    return xs, 0.5 * ((xs[-1].mean(1) @ head - y) ** 2).sum() / len(x)


def sides(blocks, head, x, y, lam):
    """the two sides of both balances, for three random projections on 3 directions in every block"""
    xs, loss = forward(blocks, head, x, y)
    weights = [w for b in blocks for w in b]
    G = torch.autograd.grad(loss + lam / 2 * sum((w**2).sum() for w in weights), weights, retain_graph=True)
    D = torch.autograd.grad(loss, xs)
    for l, (U, V) in enumerate(blocks, 1):
        for _ in range(3):
            q, _ = torch.linalg.qr(torch.randn(WIDTH, 3))
            P = q @ q.T
            yield float(((P @ V) * (P @ -G[2 * l - 1])).sum()), -float((((xs[l] - xs[l - 1]) @ P) * D[l]).sum()) - lam * float((P @ V).pow(2).sum())
            yield float(((U @ P) * (-G[2 * l - 2] @ P)).sum()), -float(((xs[l - 1] @ P) * (D[l - 1] - D[l])).sum()) - lam * float((U @ P).pow(2).sum())


print("random weights, no training")
for kind in ("two layers", "attention"):
    torch.manual_seed(3)
    x, y, blocks, head = torch.randn(EXAMPLES, TOKENS, WIDTH), torch.randn(EXAMPLES, 2), network(kind, 0.4), matrix(WIDTH, 2, 0.4)
    print(f"  {kind:10s}   largest difference of the two sides {max(abs(a - b) for a, b in sides(blocks, head, x, y, 3e-2)):.1e}")

print("the smallest example: the input is one variable on its own direction;  wanted: 6 times this variable on a second direction, nothing of it on the first")
torch.manual_seed(0)
blocks = [(matrix(3, 4, 0.3), matrix(4, 3, 0.01)) for _ in range(8)]
weights, lam, steps = [w for b in blocks for w in b], 0.01, 40000
start = torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # the variable at +1;  -1 is the mirror image, because tanh is odd
opt = torch.optim.Adam(weights, lr=3e-3)
for k in range(1, steps + 2):
    xs = [start.clone().requires_grad_(True)]
    for U, V in blocks:
        xs.append(xs[-1] + torch.tanh(xs[-1] @ U.T) @ V.T)
    loss = 0.5 * (xs[-1][0, 1] - 6) ** 2 + 0.5 * xs[-1][0, 0] ** 2
    if k > steps:
        break
    opt.param_groups[0]["lr"] = 3e-3 * min(1, k / 500) * (0.5 * (1 + math.cos(math.pi * k / steps)) + 1e-3)
    opt.zero_grad()
    (loss + lam / 2 * sum((w**2).sum() for w in weights)).backward()
    opt.step()
demand = [-float(g[0, 0]) for g in torch.autograd.grad(loss, xs)]
strength = [float(x[0, 0]) for x in xs]
print("  layer          " + " ".join(f"{l:6d}" for l in range(9)))
print("  strength       " + " ".join(f"{c:6.3f}" for c in strength))
print("  demand x 100   " + " ".join(f"{100 * q:6.3f}" for q in demand))
# at rest:  (c_l - c_{l-1}) q_l = lam |P V_l|^2   and   c_{l-1} (q_{l-1} - q_l) = lam |U_l P|^2      P: the projection on the first direction
write = [((strength[l] - strength[l - 1]) * demand[l], lam * float(V[0].square().sum())) for l, (_, V) in enumerate(blocks, 1)]
read = [(strength[l - 1] * (demand[l - 1] - demand[l]), lam * float(U[:, 0].square().sum())) for l, (U, _) in enumerate(blocks, 1)]
print(f"  at rest: largest difference of the two sides {max(abs(a - b) for a, b in write + read):.1e},  their size {min(b for _, b in write + read):.1e} to {max(b for _, b in write + read):.1e}")
