"""How alike two layers of two networks are, and how alike two samples are (Section 6.2):   python scripts/7_alike.py [networks per layer]
For every layer (p, s): the layers nearest to s of a few networks of the other folds with at least p features, p of them at random.  Two layers are foretold by the pairs of their samples; siblings are never compared.
-> tables/<pictures>_alike.npz:  "pairs" [measured, foretold, p, p', s, s'], "layers" (names of the two layers)"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES
from layersample.measure import alike, white
from layersample.networks import FOLDS, NETWORKS, SIBLINGS
from layersample.sample import cut, sources
from layersample.store import FOLD, Store

most = int(sys.argv[1]) if len(sys.argv) > 1 else 3
device = "cuda" if torch.cuda.is_available() else "cpu"
store, rows, names = Store(), [], []
for fold in FOLDS:
    rng = np.random.default_rng(40 + fold)
    new, others = [k for k in store.layers if FOLD[k[0]] == fold], [q for q in NETWORKS if FOLD[q] != fold]
    real, samples, from_ = {k: white(store.x[k].to(device)).half() for k in new}, {}, {}
    for k in new:
        p, got = store.width[k], []
        c = sources(store, others, p, store.depth[k])
        for a in rng.permutation(len(c)):
            if len(got) < most and SIBLINGS[c[a][0]] not in {SIBLINGS[b[0]] for b in got}:
                got.append((*c[a], min(p, store.width[c[a]])))
        from_[k] = got
        for a in got:
            if a not in samples:
                samples[a] = white(cut(store.x[a[:2]], a[2], rng).to(device)).half()
    known = {}
    for i, a in enumerate(new):
        for b in new[:i]:
            if SIBLINGS[a[0]] == SIBLINGS[b[0]]:
                continue
            v = []
            for c in from_[a]:
                for d in from_[b]:
                    if SIBLINGS[c[0]] != SIBLINGS[d[0]]:
                        e = tuple(sorted((c, d)))
                        if e not in known:
                            known[e] = alike(samples[c].float(), samples[d].float())
                        v.append(known[e])
            if v:
                rows.append([alike(real[a].float(), real[b].float()), np.mean(v), real[a].shape[1], real[b].shape[1], store.depth[a], store.depth[b]])
                names.append((f"{a[0]}|{a[1]}", f"{b[0]}|{b[1]}"))
    r = np.array(rows)
    print(f"folds up to {fold}: {len(r)} pairs, r {np.corrcoef(r[:, 0], r[:, 1])[0, 1]:.2f}", flush=True)
os.makedirs("tables", exist_ok=True)
np.savez(f"tables/{PICTURES}_alike.npz", pairs=np.array(rows, np.float32), layers=np.array(names))
