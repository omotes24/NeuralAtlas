"""A sample in two stages, a network first and then its features (Section 4.3):   python scripts/4_two_stage.py [--any-depth] [--same-build]
For a layer of width p at depth s, and every network that may be used (networks.others) whose layer nearest to s has at least p features: p of them at random, measured like a layer.
--any-depth: the depth is not looked at (Appendix D)
--same-build: networks of the same build are used as well, if they are in another fold (Section 7)
-> tables/<pictures>_two_stage.npz (or _any_depth.npz, _same_build.npz):  "key" (network|block|p) of every table, "table", "right", "read", and "used": the tables that foretell every layer.
Their mean, in which siblings count as one, is the prediction (score.foretell)."""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES, score
from layersample.measure import Properties, groupings
from layersample.networks import NETWORKS, others
from layersample.properties import properties
from layersample.sample import cut, sources, sources_any_depth
from layersample.store import Store

any_depth, same_build = "--any-depth" in sys.argv, "--same-build" in sys.argv
device = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(78 if any_depth else 77 if same_build else 79)
store, groups = Store(), groupings(device)
read = Properties(properties()[1], device) if PICTURES == "ade" and not any_depth and not same_build else None
numbers, used, chosen = {}, [], {}  # (network, block, p) -> number of its table;  layers of the same width share the tables
for q, l in store.layers:
    p = store.width[q, l]
    if any_depth:
        if p not in chosen:
            chosen[p] = sources_any_depth(store, NETWORKS, p, rng)
        from_ = [k for k in chosen[p] if k[0] in others(q)]
    else:
        from_ = sources(store, others(q, same_build), p, store.depth[q, l])
    used.append([numbers.setdefault((*k, min(p, store.width[k])), len(numbers)) for k in from_])
print(len(store.layers), "layers,", len(numbers), "tables", flush=True)
tables, right, seen, start = np.zeros((len(numbers), score.ENDS[-1]), np.float16), np.zeros((len(numbers), 5)), [], time.time()
for i, (q, l, p) in enumerate(numbers):
    x = cut(store.x[q, l], p, rng).to(device).float()
    t, r = zip(*[g(x) for g in groups.values()])
    tables[i], right[i] = np.concatenate(t), r
    if read:
        seen.append(read(x).astype(np.float32))
    if i % 100 == 99:
        print(i + 1, f"{time.time() - start:.0f} s", flush=True)
os.makedirs("tables", exist_ok=True)
np.savez(f"tables/{PICTURES}_{'any_depth' if any_depth else 'same_build' if same_build else 'two_stage'}.npz", layers=np.array([f"{q}|{l}" for q, l in store.layers]), key=np.array([f"{q}|{l}|{p}" for q, l, p in numbers]), table=tables, right=right, read=np.array(seen), used=np.array([" ".join(map(str, u)) for u in used]))
layers, _, _, real = score.load()
foretold, _ = score.foretell(tables, [k[0] for k in numbers], used)
common = score.mean_table(layers, real)
print(f"share of what differs between the layers: {'places' if PICTURES == 'ade' else 'things'} {score.share(real, foretold, common):.3f}, looks {score.share_looks(real, foretold, common):.3f}")
