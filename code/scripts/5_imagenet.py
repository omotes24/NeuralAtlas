"""The images for the training (Appendix K):   python scripts/5_imagenet.py <folder with one folder of JPEG files for each of the 1,000 classes>

writes  data/imagenet/x_00.npy ... x_63.npy   uint8 [n, 128, 128, 3], the shorter side 128 pixels, the middle square;  every image goes to a file drawn at random, so that every file is a random sample of all
        data/imagenet/y_00.npy ... y_63.npy   class 0 ... 999, in the order of the names of the folders
The networks learn from the files 0-62;  the rates of right answers come from the file 63.  63 GB are needed."""

import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

FILES, OUT = 64, "data/imagenet"


def small(path):
    im = Image.open(path)
    im.draft("RGB", (256, 256))
    im = im.convert("RGB")
    s = 256 / min(im.size)
    w, h = (max(256, round(v * s)) for v in im.size)
    left, top = (w - 256) // 2, (h - 256) // 2
    return np.asarray(im.resize((w, h), Image.BILINEAR).crop((left, top, left + 256, top + 256)).reduce(2))


if __name__ == "__main__":
    root = sys.argv[1]
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}"))
    all_ = [(f"{root}/{c}/{f}", k) for k, c in enumerate(classes) for f in sorted(os.listdir(f"{root}/{c}")) if f.lower().endswith((".jpeg", ".jpg"))]
    where = np.random.default_rng(3).integers(0, FILES, len(all_))
    os.makedirs(OUT, exist_ok=True)
    with Pool() as pool:
        for i in range(FILES):
            part = [all_[j] for j in np.flatnonzero(where == i)]
            np.save(f"{OUT}/x_{i:02d}.npy", np.stack(pool.map(small, [p for p, _ in part], chunksize=32)))
            np.save(f"{OUT}/y_{i:02d}.npy", np.array([k for _, k in part], np.int16))
            print(i, len(part), flush=True)
