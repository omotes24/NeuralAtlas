"""The 16 tasks of VTAB (Section 4.3, Appendix C):   python scripts/3_vtab.py

reads   huggingface.co/datasets/clip-benchmark/wds_vtab-<task>
writes  data/vtab/<task>_train.npy (at most 10,000 images), data/vtab/<task>_test.npy (at most 5,000), data/vtab/<task>.npz (labels)

Every image is resized to 224 x 224 without cropping.  Of tasks with many files, evenly spaced files are used."""

import io
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.names import TASKS

Image.MAX_IMAGE_PIXELS = None
MOST, FILES = {"train": 10000, "test": 5000}, {"clevr": 2, "kitti": 9, "pcam": 3, "dsprites": 8, "svhn": 4}


def small(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC), np.uint8)


os.makedirs("data/vtab", exist_ok=True)
for task in TASKS:
    if os.path.exists(f"data/vtab/{task}.npz"):
        continue
    repo, labels = f"clip-benchmark/wds_vtab-{task}", {}
    files = [q.rfilename for q in HfApi().repo_info(repo, repo_type="dataset").siblings]
    for part in ("train", "test"):
        tars = sorted(q for q in files if q.startswith(part + "/") and q.endswith(".tar"))
        few = min(FILES.get(task.split("_")[0], 99), len(tars))
        image, label = {}, {}
        for q in [tars[i] for i in np.unique(np.linspace(0, len(tars) - 1, few).round().astype(int))]:
            with tarfile.open(hf_hub_download(repo, q, repo_type="dataset")) as z:
                for m in z:
                    if m.isfile():
                        name, _, kind = m.name.partition(".")
                        if kind == "cls":
                            label[q, name] = int(z.extractfile(m).read())
                        elif kind in ("jpg", "jpeg", "png", "webp"):
                            image[q, name] = z.extractfile(m).read()
        keys = sorted(set(image) & set(label), key="|".join)
        keys = [keys[i] for i in np.random.default_rng(0).permutation(len(keys))[: MOST[part]]]
        with ThreadPoolExecutor(12) as pool:
            np.save(f"data/vtab/{task}_{part}.npy", np.stack(list(pool.map(lambda k: small(image[k]), keys))))
        labels[part] = np.array([label[k] for k in keys])
    np.savez(f"data/vtab/{task}.npz", **labels)
    print(task, {k: len(v) for k, v in labels.items()}, "classes", len(np.unique(labels["train"])), flush=True)
