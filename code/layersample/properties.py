"""Named properties of the pictures of ADE20K (Section 6.3): things and scenes that people named, and looks computed from the pixels."""

import json
import os

import numpy as np


THINGS = json.load(open(os.path.join(os.path.dirname(__file__), "things.json")))  # the 299 things that are used: whole objects that cover a part of at least 50 pictures


def properties():
    """names, values [pictures, properties] with mean 0 and variance 1;  things: the root of the share of the picture that they cover"""
    told = json.load(open("data/ade.json"))
    names = {}
    for r in told:
        for number, (name, _) in r["names"].items():
            names.setdefault(number, name)
    column = {number: THINGS.index(name) for number, name in names.items() if name in set(THINGS)}
    cover = np.zeros((len(told), len(THINGS)))
    for i, r in enumerate(told):
        for number, a in r["area"].items():
            if number in column:
                cover[i, column[number]] += a
    cover = np.sqrt(cover / 256**2)
    out = {name: cover[:, j] for j, name in enumerate(THINGS)}
    colour, layout, texture, outline = (np.load(f"data/ade_{n}.npy").astype(float) for n in ("colour", "layout", "texture", "outline"))  # cues.py
    level = np.stack(np.meshgrid(*[np.arange(5) / 4] * 3, indexing="ij"), -1).reshape(125, 3)
    share = colour**2
    rgb = share @ level / share.sum(1, keepdims=True)  # mean colour
    grid, sizes = layout.reshape(-1, 12, 12), texture.reshape(len(texture), 6, 10)
    edges = (outline**2).reshape(len(outline), 8, 4, 4)  # 8 directions, 4 rows, 4 columns
    edges = edges / (edges.sum((1, 2, 3), keepdims=True) + 1e-12)
    turn, place = edges.sum((2, 3)), edges.sum(1)
    out |= {
        "look: brightness": layout.mean(1),
        "look: red": rgb[:, 0] - rgb[:, 1:].mean(1),
        "look: green": rgb[:, 1] - rgb[:, [0, 2]].mean(1),
        "look: blue": rgb[:, 2] - rgb[:, :2].mean(1),
        "look: colourfulness": rgb.std(1),
        "look: contrast": layout.std(1),
        "look: top brighter": grid[:, :6].mean((1, 2)) - grid[:, 6:].mean((1, 2)),
        "look: left brighter": grid[:, :, :6].mean((1, 2)) - grid[:, :, 6:].mean((1, 2)),
        "look: middle brighter": grid[:, 3:9, 3:9].mean((1, 2)) - grid.mean((1, 2)),
        "look: fine texture": sizes[:, 0].mean(1),
        "look: coarse texture": sizes[:, 5].mean(1),
        "look: fine against coarse": sizes[:, 0].mean(1) - sizes[:, 5].mean(1),
        "look: edges lying": turn[:, 3] + turn[:, 4] - turn[:, 0] - turn[:, 7],
        "look: edges slanted": turn[:, 1] + turn[:, 2] - turn[:, 5] - turn[:, 6],
        **{f"look: direction {k}": turn[:, k] for k in range(8)},
        "look: edges above": place[:, :2].sum((1, 2)) - place[:, 2:].sum((1, 2)),
        "look: edges left": place[:, :, :2].sum((1, 2)) - place[:, :, 2:].sum((1, 2)),
        "look: edges middle": place[:, 1:3, 1:3].sum((1, 2)),
        "look: edges everywhere": outline.sum(1),
    }
    first, second = (np.array([r["scene"][i] if len(r["scene"]) > i else "" for r in told]) for i in (0, 1))
    out["scene: outdoors"] = (first == "outdoor") * 1.0 - (first == "indoor") * 1.0
    for s in ("urban", "nature landscape", "home or hotel", "work place", "shopping and dining", "sports and leisure", "transportation", "cultural", "industrial"):
        out["scene: " + s] = (second == s) * 1.0
    out["count: kinds of things"] = np.log1p(np.array([len(r["names"]) for r in told], float))
    out["count: things"] = np.log1p(np.array([sum(n for _, n in r["names"].values()) for r in told], float))
    for t in ("sky", "wall", "building", "tree", "grass", "road", "person", "floor", "sea", "mountain"):  # all kinds with this name together
        out["area: " + t] = np.sqrt(np.array([sum(r["area"].get(i, 0) for i, (name, _) in r["names"].items() if name.split(",")[0] == t) for r in told]) / 256**2)
    y = np.stack(list(out.values()), 1)
    return list(out), (y - y.mean(0)) / y.std(0)
