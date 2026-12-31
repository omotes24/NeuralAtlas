"""The images on which the separability is measured (Appendix D):   python scripts/1_images.py ade | coco | names | coco_names

ade     reads   data/ade/*.parquet: huggingface.co/datasets/1aurent/ADE20K
                data/categories_places365.txt: github.com/CSAILVision/places365 (the names of the kinds of places)
        writes  data/ade.npy, data/ade_labels.npz: places, and 40 classes by each of colour, texture, layout and outline
coco    reads   data/coco/*.parquet: huggingface.co/datasets/detection-datasets/coco, the validation images and parts 0-7 of the 40 parts of the training images
        writes  data/coco.npy, data/coco_labels.npz: instead of the place, the kind of thing that covers most of the image, if it covers at least 5 %
names   reads   data/ade/*.parquet
        writes  data/ade_names.npy: the number of what is at each of 64 x 64 places of the images of ADE20K (for scripts/17_two_ends.py)
coco_names
        reads   data/coco/*.parquet, data/stuffthingmaps_trainval2017.zip: github.com/nightrome/cocostuff
        writes  data/coco_names.npy: the same for COCO, 80 things and 91 kinds of background

Every image: the shorter side 256 pixels, the middle square.
k-means gives other classes on another machine.  The classes of the paper are in results/ade_labels.npz and results/coco_labels.npz:  copy them to data/ to measure the same pairs."""

import glob
import io
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
SIDE = 256


def square(im, how):
    while how != Image.NEAREST and min(im.size) >= 2 * SIDE:
        im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
    k = SIDE / min(im.size)
    im = im.resize(tuple(max(SIDE, round(x * k)) for x in im.size), resample=how)
    left, top = (im.size[0] - SIDE) // 2, (im.size[1] - SIDE) // 2
    return np.array(im.crop((left, top, left + SIDE, top + SIDE)))


def image(r):
    return square(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"), Image.BICUBIC)


def ade(job):
    file, group = job
    rows = pq.ParquetFile(file).read_row_group(group, columns=["image", "folder"]).to_pylist()
    x, folders = [], []
    for r in rows:
        x.append(image(r))
        folders.append(r["folder"])
    return np.stack(x), folders


def coco(job):
    file, group = job
    x, kinds = [], []
    for r in pq.ParquetFile(file).read_row_group(group, columns=["image", "objects"]).to_pylist():
        im, o, cover = Image.open(io.BytesIO(r["image"]["bytes"])), r["objects"], np.zeros(80)
        x.append(image(r))
        k = SIDE / min(im.size)
        left, top = ((round(v * k) - SIDE) / 2 for v in im.size)
        for kind, (x0, y0, x1, y1), area in zip(o["category"], o["bbox"], o["area"]):  # share of the square that is covered
            x0, y0, x1, y1 = x0 * k - left, y0 * k - top, x1 * k - left, y1 * k - top
            inside = max(min(x1, SIDE) - max(x0, 0), 0) * max(min(y1, SIDE) - max(y0, 0), 0)
            cover[kind] += area * k**2 * inside / max((x1 - x0) * (y1 - y0), 1e-6) / SIDE**2
        cover = np.minimum(cover, 1)
        kinds.append(int(cover.argmax()) if cover.max() >= 0.05 else -1)
    return np.stack(x), kinds


def names(job):
    file, group = job
    out = []
    for r in pq.ParquetFile(file).read_row_group(group, columns=["segmentations"]).to_pylist():
        m = np.array(Image.open(io.BytesIO(r["segmentations"][0]["bytes"])).convert("RGB")).astype(np.int32)
        m = square(Image.fromarray((m[..., 0] // 10 * 256 + m[..., 1]).astype(np.int32), mode="I"), Image.NEAREST)
        out.append(m[2::4, 2::4].astype(np.int16))
    return np.stack(out)


def coco_names(job):
    file, group = job
    maps, out = zipfile.ZipFile("data/stuffthingmaps_trainval2017.zip"), []
    for r in pq.ParquetFile(file).read_row_group(group, columns=["image_id"]).to_pylist():
        name = f"{int(r['image_id']):012d}.png"
        folder = "train2017" if f"train2017/{name}" in maps.NameToInfo else "val2017"
        out.append(square(Image.open(io.BytesIO(maps.read(f"{folder}/{name}"))).convert("L"), Image.NEAREST)[2::4, 2::4].astype(np.int16))
    return np.stack(out)


def by_cues(images, device="cuda"):
    """40 classes of images by each of the four statistics"""
    import torch
    from sklearn.cluster import KMeans

    from unimodal.cues import CUES

    out = {}
    for name, cue in CUES.items():
        v = []
        with torch.no_grad():
            for i in range(0, len(images), 128):
                v.append(cue(torch.from_numpy(images[i : i + 128]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1).float().cpu().numpy())
        v = np.concatenate(v)
        v = (v - v.mean(0)).astype(np.float64)
        out[name] = KMeans(40, n_init=4, random_state=0).fit(v / np.sqrt((v**2).sum(1).mean())).labels_
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    folder = {"names": "ade", "coco_names": "coco"}.get(which, which)
    jobs = [(f, g) for f in sorted(glob.glob(f"data/{folder}/*.parquet")) for g in range(pq.ParquetFile(f).metadata.num_row_groups)]
    with Pool() as pool:
        parts = pool.map({"ade": ade, "coco": coco, "names": names, "coco_names": coco_names}[which], jobs, chunksize=1)
    if "names" in which:
        np.save(f"data/{folder}_names.npy", np.concatenate(parts))
        sys.exit()
    x, told = np.concatenate([p[0] for p in parts]), [r for p in parts for r in p[1]]
    np.save(f"data/{which}.npy", x)
    if which == "ade":
        known = sorted({line.split()[0][3:] for line in open("data/categories_places365.txt")})
        told = [known.index(k) if k in known else -1 for k in (f.split("/")[-1].replace("__", "/") for f in told)]
    np.savez(f"data/{which}_labels.npz", places=np.array(told), **by_cues(x))
