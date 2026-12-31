"""Where is the ability to tell the 1,000 names of ImageNet highest?  (Section 3.5):   python scripts/26_imagenet_names.py images <folder>,   then   ... eleven | <name of a network in timm> ...

images  reads   the validation images of ImageNet: <folder>/<name of the class>/*.JPEG, 50 images for each of the 1,000 classes
        writes  data/imagenet_names.npy: the shorter side 256 pixels, the middle square;  data/imagenet_names_labels.npz
eleven  writes  tables/imagenet_names.npz: <network> = ln d' [2 halves of the images, at most 14 layers, 20,000 of the 499,500 pairs of names, drawn once]"""

import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
DRAWN = 20000


def square(file, side=256):
    from PIL import Image

    im = Image.open(file).convert("RGB")
    k = side / min(im.size)
    im = im.resize([max(side, round(q * k)) for q in im.size], Image.BICUBIC)
    left, top = ((q - side) // 2 for q in im.size)
    return np.asarray(im.crop((left, top, left + side, top + side)))


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    if sys.argv[1] == "images":
        kinds = sorted(glob.glob(f"{sys.argv[2]}/*/"))
        files = [(f, k) for k, d in enumerate(kinds) for f in sorted(glob.glob(f"{d}*.JPEG"))]
        with Pool() as pool:
            np.save("data/imagenet_names.npy", np.stack(pool.map(square, [f for f, _ in files], chunksize=64)))
        np.savez("data/imagenet_names_labels.npz", names=np.array([k for _, k in files]))
        sys.exit()

    import torch

    from unimodal.names import SETS
    from unimodal.networks import Layers
    from unimodal.separability import Separability

    x = np.load("data/imagenet_names.npy", mmap_mode="r")
    measure = Separability(dict(np.load("data/imagenet_names_labels.npz")), device="cuda", least=20)
    drawn = np.sort(np.random.default_rng(0).choice(measure.ends[-1], DRAWN, replace=False))
    os.makedirs("tables", exist_ok=True)
    path = "tables/imagenet_names.npz"
    out = dict(np.load(path)) if os.path.exists(path) else {}
    for name in [n for a in sys.argv[1:] for n in SETS.get(a, [a])]:
        if name not in out:
            features = Layers(name, most=14)(x)
            out[name] = np.stack([measure(features[:, l].to("cuda"))[:, drawn] for l in range(features.shape[1])], 1).astype(np.float32)
            np.savez(path, **out)
            del features
            torch.cuda.empty_cache()
        mean = out[name].mean((0, 2))
        print(f"{name:52s} mean ln d' " + " ".join(f"{q:.2f}" for q in mean) + f"   highest in the measured layer {mean.argmax() + 1} of {len(mean)}", flush=True)
