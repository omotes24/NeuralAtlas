"""Two neighbouring blocks of a trained transformer change places, or one block is left out (Appendix J.1):   python scripts/20_exchange.py <networks in timm>

reads   data/ade.npy, data/ade_labels.npz (scripts/1_images.py ade);  half of the images are used
writes  tables/exchange.json: <network> = the change of ln d' in the last layer (root mean square over the pairs of classes, without the noise of the measurement)
        exchange: blocks l and l + 1 change places, l = 1, 2, ...;   left_out: block l is left out
If all blocks computed the same, as in Theorem 2, the exchange would change nothing."""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.networks import Layers, pictures
from unimodal.ratio import classifications
from unimodal.separability import Separability

BATCH = 32


class Stop(Exception):
    pass


def last_layers(name, x):
    """the features of the last layer:  [network as it is, blocks 1 and 2 exchanged, ..., block 1 left out, ...]"""
    layers = Layers(name)
    blocks, start = layers.net.blocks, {}
    for b in blocks:
        b._forward_hooks.clear()

    def keep(module, inputs, more):
        start.update(h=inputs[0], more=more)
        raise Stop

    blocks[0].register_forward_pre_hook(keep, with_kwargs=True)

    def go(h, which):
        for b in which:
            h = b.forward(h, **start["more"])
        return h

    out = [[] for _ in range(2 * len(blocks))]
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            y = pictures(x[i : i + BATCH], "cuda")
            if y.shape[-1] != layers.side:
                y = F.interpolate(y, size=layers.side, mode="bicubic", antialias=True).clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                try:
                    layers.net.forward_features((y - layers.mean) / layers.std)
                except Stop:
                    h = [start["h"]]
                for b in blocks:
                    h.append(go(h[-1], [b]))
                ends = [h[-1]]
                ends += [go(h[l], [blocks[l + 1], blocks[l], *blocks[l + 2 :]]) for l in range(len(blocks) - 1)]
                ends += [go(h[l], blocks[l + 1 :]) for l in range(len(blocks))]
            for o, e in zip(out, ends):
                o.append(e[:, layers.first :].float().mean(1).cpu())
    return [torch.cat(o) for o in out], len(blocks)


if __name__ == "__main__":
    x, labels = np.load("data/ade.npy", mmap_mode="r"), dict(np.load("data/ade_labels.npz"))
    some = np.sort(np.random.default_rng(3).permutation(len(x))[: len(x) // 2])
    measure = Separability({k: v[some] for k, v in labels.items()}, device="cuda", least=20)
    _, weight = classifications(measure.ends)
    os.makedirs("tables", exist_ok=True)
    path = "tables/exchange.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name in sys.argv[1:]:
        ends, blocks = last_layers(name, x[some])
        v = [measure(e.cuda()).astype(float) for e in ends]
        change = [float(np.sqrt(max(0, ((q[0] - v[0][0]) * (q[1] - v[0][1])) @ weight))) for q in v[1:]]
        exchange, left_out = change[: blocks - 1], change[blocks - 1 :]
        out[name] = dict(exchange=exchange, left_out=left_out)
        json.dump(out, open(path, "w"), indent=1)
        beside = (np.array(left_out[1:]) + np.array(left_out[:-1])) / 2
        print(f"{name}   exchange {np.mean(exchange):.3f}   one of the two blocks left out {beside.mean():.3f}   {np.mean(exchange) / beside.mean():.2f} times", flush=True)
        torch.cuda.empty_cache()
