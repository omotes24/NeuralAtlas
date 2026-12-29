"""The main numbers of the paper, from the measured values in results/sample.npz (numpy is enough):   python scripts/recompute.py"""

import os

import numpy as np

z = np.load(os.path.join(os.path.dirname(__file__), "..", "results", "sample.npz"), allow_pickle=True)
depth, var = z["dep"], z["var"]
PLACES, LOOKS = [0], [1, 2, 3, 4]
PARTS = (("first half", depth <= 0.5), ("second half", depth > 0.5), ("last", depth == 1), ("all", depth > 0))


def errors(name, groupings):
    s = z[f"sc|{name}"]
    return sum((1 - s[:, 3 * i]) * var[:, i] for i in groupings)


def share(name, groupings, q):
    """share of what differs between the layers that is foretold (Equation 3)"""
    a, b = errors(name, groupings), errors("mean", groupings)
    q = q & np.isfinite(a)
    return 1 - a[q].sum() / b[q].sum()


print(f"{len(depth)} layers of {len({str(t).rsplit('|', 1)[0] for t in z['te']})} networks, each foretold from networks of another fold and of another build\n")
print("share of what differs between the layers        kinds of places                          looks")
print(" " * 40 + ("".join(f"{n:>13s}" for n, _ in PARTS)) * 2)
for key, name in (("mean", "mean of all layers"), ("same", "mean of the layers at the same depth"), ("any", "sample, depth not looked at"), ("sample", "sample"), ("reg", "regression on width and depth"), ("mixed", "sample, features of all networks mixed"), ("sample_kin", "sample, same build used as well"), ("same_kin", "same depth, same build used as well"), ("reg_kin", "regression, same build used as well")):
    if f"sc|{key}" in z.files:
        print(f"{name:40s}" + "".join(f"{share(key, g, q):13.2f}" for g in (PLACES, LOOKS) for _, q in PARTS))

real = z["right|real"]
print("\nright answers, foretold and measured      places colour texture layout outline")
for key in ("sample", "same", "reg", "mixed", "sample_kin"):
    new = z[f"right|{key}"]
    print(f"   {key:10s} correlation                " + " ".join(f"{np.corrcoef(real[:, i], new[:, i])[0, 1]:6.2f}" for i in range(5)))
    print(f"   {key:10s} mean difference (points)   " + " ".join(f"{100 * (new - real)[:, i].mean():6.1f}" for i in range(5)))

print("\ndistance of a new network from the mean of the others, in distances of one of the others:", np.nanmedian(z["dist"], 0).round(2))
for key, name in (("raw", "before"), ("left", "after the sample has been taken off")):
    c = z[f"corr|{key}"]
    print(f"correlation of two networks at the same depth, {name:36s} another build {c[c[:, 3] == 0, 0].mean():5.2f}   same build {c[c[:, 3] == 1, 0].mean():5.2f}")
if "sim" in z.files:
    s = z["sim"].astype(float)
    s = s[np.isfinite(s[:, 1])]
    print(f"\nhow alike two layers are, foretold by two samples: {len(s)} pairs, r {np.corrcoef(s[:, 0], s[:, 1])[0, 1]:.2f}, share {1 - ((s[:, 0] - s[:, 1]) ** 2).sum() / ((s[:, 0] - s[:, 0].mean()) ** 2).sum():.2f}")
