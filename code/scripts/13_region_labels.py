"""The pictures and the right answers of the tasks of small regions (Appendix E and M.2):   python scripts/13_region_labels.py ade | coco | sun | vos | classes

ade      reads   data/ade/*.parquet (as scripts/1_images.py)
         writes  data/regions/ade_names.npy, ade_parts.npy, ade_objects.npy: the name, the name of the part and the number of the object at every pixel, 0 for none
                 data/regions/ade_learn.npy: the images that are not of the validation part
coco     reads   data/coco_train/*.parquet: huggingface.co/datasets/detection-datasets/coco, parts 0-9 of the 40 parts of the training images
                 data/coco_val/*.parquet: the validation images of the same data set
                 data/coco_train/annotations_trainval2017.zip: images.cocodataset.org/annotations
         writes  data/regions/coco.npy (pictures), coco_boxes.npy: picture, kind, x0, y0, x1, y1, share of the box that is left;  coco_joints.npy: picture, joint, x, y
                 data/regions/coco_val.npy, coco_val_boxes.npy
sun      reads   data/SUNRGBD.zip: rgbd.cs.princeton.edu
         writes  data/regions/sun.npy (pictures), sun_depth.npy (metres), sun_normal.npy (direction of the surface, times 127)
vos      reads   data/youtube_vos_train.tar: youtube-vos.org, the training part of 2019
         writes  data/regions/vos.npy (frames), vos_objects.npy, vos_video.npy, vos_quarter.npy
classes  reads   what the first three have written;  needs a GPU
         writes  data/regions/classes.npz: the names and the parts that are used, 40 colours, 40 directions of strokes and 40 directions of surfaces (k-means), the quarters of the depth

Every picture and every map: the shorter side 256 pixels, the middle square.
k-means gives other classes on another machine.  The classes of the paper are in results/region_classes.npz:  copy it to data/regions/classes.npz to measure the same pairs."""

import glob
import io
import json
import os
import sys
import tarfile
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/..")
SIDE, OUT, LEAST = 256, "data/regions", 40


def frame(size):
    """size of a picture when its shorter side is 256, and the left upper corner of the middle square"""
    k = SIDE / min(size)
    s = tuple(max(SIDE, round(x * k)) for x in size)
    return s, (s[0] - SIDE) // 2, (s[1] - SIDE) // 2


def square(im, how=Image.BICUBIC):
    while how != Image.NEAREST and min(im.size) >= 2 * SIDE:
        im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
    s, left, top = frame(im.size)
    return np.array(im.resize(s, resample=how).crop((left, top, left + SIDE, top + SIDE)))


def groups(files):
    import pyarrow.parquet as pq

    return [(f, g) for f in sorted(files) for g in range(pq.ParquetFile(f).num_row_groups)]


def rows(job, columns=None):
    import pyarrow.parquet as pq

    return pq.ParquetFile(job[0]).read_row_group(job[1], columns=columns).to_pylist()


def opened(b, how="RGB"):
    return Image.open(io.BytesIO(b)).convert(how)


def ade(job):
    names, parts, objects = [], [], []
    for r in rows(job, ["segmentations"]):
        maps = [square(opened(s["bytes"]), Image.NEAREST).astype(np.uint16) for s in r["segmentations"][:2]]
        name = [m[..., 0] // 10 * 256 + m[..., 1] for m in maps]  # the code of ADE20K: red and green give the name, blue the object
        names.append(name[0])
        objects.append(maps[0][..., 2].astype(np.uint8))
        parts.append(name[1] if len(name) > 1 else np.zeros((SIDE, SIDE), np.uint16))
    return np.stack(names), np.stack(parts), np.stack(objects), ["validation" in job[0]] * len(names)


def coco(job):
    x, boxes, ids = [], [], []
    for r in rows(job):
        im = opened(r["image"]["bytes"])
        (w, h), (s, left, top) = im.size, frame(im.size)
        x.append(square(im))
        ids.append(r["image_id"])
        b = []
        for kind, q in zip(r["objects"]["category"], r["objects"]["bbox"]):
            x0, y0, x1, y1 = q[0] * s[0] / w - left, q[1] * s[1] / h - top, q[2] * s[0] / w - left, q[3] * s[1] / h - top
            whole = max((x1 - x0) * (y1 - y0), 1e-9)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, SIDE), min(y1, SIDE)
            b.append((kind, x0, y0, x1, y1, max(x1 - x0, 0) * max(y1 - y0, 0) / whole))
        boxes.append(b)
    return np.stack(x), boxes, ids


def joints(ids):
    """the visible joints of people inside the squares: picture, joint, x, y"""
    j = json.load(zipfile.ZipFile("data/coco_train/annotations_trainval2017.zip").open("annotations/person_keypoints_train2017.json"))
    size, people, out = {i["id"]: (i["width"], i["height"]) for i in j["images"]}, {}, []
    for a in j["annotations"]:
        if a["num_keypoints"] > 0 and not a["iscrowd"]:
            people.setdefault(a["image_id"], []).append(np.reshape(a["keypoints"], (17, 3)))
    for n, i in enumerate(ids):
        (w, h), (s, left, top) = size[i], frame(size[i])
        for person in people.get(i, []):
            for k, (x, y, seen) in enumerate(person):
                x, y = (x + 0.5) * s[0] / w - left, (y + 0.5) * s[1] / h - top
                if seen == 2 and 0 <= x < SIDE and 0 <= y < SIDE:
                    out.append((n, k, x, y))
    return np.array(out, np.float32)


def smooth(a, r=4):
    """mean over squares of 9 x 9 pixels"""
    c, d = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").cumsum(0).cumsum(1), 2 * r + 1
    return (c[d:, d:] - c[:-d, d:] - c[d:, :-d] + c[:-d, :-d]) / d**2


def sun(folder):
    """picture, depth in metres, and direction of the surface from the points of the smoothed depth"""
    try:
        z = zipfile.ZipFile("data/SUNRGBD.zip")
        im, raw = opened(z.read(folder["image"])), np.array(Image.open(io.BytesIO(z.read(folder["depth"])))).astype(np.uint16)
        depth = np.minimum((((raw >> 3) | (raw << 13)) & 0xFFFF).astype(np.float32) / 1000, 8)  # as the toolbox of the data set reads it
        camera, (w, h) = np.array(z.read(folder["camera"]).decode().split(), float).reshape(3, 3), im.size
        if depth.shape != (h, w):
            return None
        s, left, top = frame((w, h))
        depth = np.array(Image.fromarray(depth).resize(s, resample=Image.NEAREST))
        fx, fy, cx, cy = camera[0, 0] * s[0] / w, camera[1, 1] * s[1] / h, camera[0, 2] * s[0] / w, camera[1, 2] * s[1] / h
        known = smooth((depth > 0).astype(np.float64))
        d = smooth(depth.astype(np.float64)) / np.maximum(known, 1e-6)
        v, u = np.mgrid[0 : s[1], 0 : s[0]]
        points = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], 2)
        du, dv = np.zeros_like(points), np.zeros_like(points)
        du[:, 3:-3], dv[3:-3] = points[:, 6:] - points[:, :-6], points[6:] - points[:-6]
        n = np.cross(du, dv)
        length = np.linalg.norm(n, axis=2, keepdims=True)
        n = np.where(length > 0, n / np.maximum(length, 1e-12), 0)
        n[n[..., 2] > 0] *= -1  # towards the camera
        n[known < 0.9] = 0
        cut = (slice(top, top + SIDE), slice(left, left + SIDE))
        return square(im), depth[cut].astype(np.float16), np.round(n[cut] * 127).astype(np.int8)
    except Exception:
        return None


def sun_folders():
    folders = {}
    for name in zipfile.ZipFile("data/SUNRGBD.zip").namelist():
        d, file = os.path.split(name)
        above, last = os.path.split(d)
        if file == "intrinsics.txt":
            folders.setdefault(d, {})["camera"] = name
        elif last == "image" and file.lower().endswith((".jpg", ".png")):
            folders.setdefault(above, {})["image"] = name
        elif last == "depth" and file.lower().endswith(".png"):
            folders.setdefault(above, {})["depth"] = name
    return [folders[d] for d in sorted(folders) if len(folders[d]) == 3]


def vos(places):
    """the frames of one video, read straight from the places in the archive"""
    x, y = [], []
    with open("data/youtube_vos_train.tar", "rb") as f:
        for picture, objects in places:
            for (start, size), how, out in ((picture, Image.BICUBIC, x), (objects, Image.NEAREST, y)):
                f.seek(start)
                im = Image.open(io.BytesIO(f.read(size)))
                out.append(square(im.convert("RGB") if how == Image.BICUBIC else im, how))
    return np.stack(x), np.stack(y)


def vos_videos(most=16, least=8):
    """at most 16 frames of every video, at equal distances, a number that can be divided by four"""
    videos, jobs = {}, []
    with tarfile.open("data/youtube_vos_train.tar") as t:
        for m in t:
            if m.isfile() and m.name.endswith((".jpg", ".png")):
                video, file = m.name.split("/")[-2:]
                videos.setdefault(video, {}).setdefault(file[:-4], {})[file[-3:]] = (m.offset_data, m.size)
    for video in sorted(videos):
        both = [k for k in sorted(videos[video]) if len(videos[video][k]) == 2]
        if len(both) >= least:
            use = np.linspace(0, len(both) - 1, min(most, len(both) // 4 * 4)).round().astype(int)
            jobs.append([(videos[video][both[i]]["jpg"], videos[video][both[i]]["png"]) for i in use])
    return jobs


def classes(device="cuda"):
    import torch

    from unimodal.networks import pictures
    from unimodal.regions import k_means, majority, means, quarters, strokes

    learn, out = np.load(f"{OUT}/ade_learn.npy"), {}
    part = quarters(len(learn))
    x = np.load("data/ade.npy", mmap_mode="r")
    for name, every in (("names", 7), ("parts", 5)):  # the classes that 40 pictures of both halves show
        maps = np.load(f"{OUT}/ade_{name}.npy", mmap_mode="r")
        known = np.unique(maps[::every])
        known = known[known > 0]
        look = torch.full((65536,), len(known), device=device)
        look[torch.as_tensor(known.astype(np.int64), device=device)] = torch.arange(len(known), device=device)
        seen = np.zeros((4, len(known)), int)
        for i in range(0, len(learn), 128):
            m = torch.from_numpy(maps[learn[i : i + 128]].astype(np.int64)).to(device)
            for p, kinds in zip(part[i : i + 128], majority(look[m], 14, 14, len(known)).cpu().numpy()):
                seen[p, np.unique(kinds[kinds >= 0])] += 1
        out[name] = known[(seen[0] + seen[1] >= LEAST) & (seen[2] + seen[3] >= LEAST)]
    some = np.sort(np.random.default_rng(1).choice(learn, 3000, replace=False))
    colour, stroke = [], []
    for i in range(0, len(some), 128):
        y = pictures(x[some[i : i + 128]], device)
        colour.append(means(y, 14).reshape(-1, 3))
        stroke.append(strokes(y, 14).reshape(-1, 8))
    order = torch.randperm(14 * 14 * len(some), generator=torch.Generator(device=device).manual_seed(0), device=device)[:200000]
    out["colour"], out["stroke"] = (k_means(torch.cat(v)[order]).cpu().numpy() for v in (colour, stroke))
    if os.path.exists(f"{OUT}/sun.npy"):
        from unimodal.regions import surfaces

        depth, normal = (np.load(f"{OUT}/sun_{k}.npy", mmap_mode="r") for k in ("depth", "normal"))
        z, n = zip(*(surfaces(depth[i : i + 64], normal[i : i + 64], 14, device) for i in range(0, len(depth), 64)))
        z, n = torch.cat(z).reshape(-1), torch.cat(n).reshape(-1, 3)
        z, n = z[~z.isnan()], n[~n.isnan().any(1)]
        rng = torch.Generator(device=device).manual_seed(0)
        out["depth"] = torch.quantile(z[torch.randperm(len(z), generator=rng, device=device)[:1000000]], torch.tensor([0.25, 0.5, 0.75], device=device)).cpu().numpy()
        out["normal"] = k_means(n[torch.randperm(len(n), generator=rng, device=device)[:200000]], sphere=True).cpu().numpy()
    np.savez(f"{OUT}/classes.npz", **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    which = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if which == "classes":
        classes()
        sys.exit()
    with Pool() as pool:
        if which == "ade":
            names, parts, objects, validation = zip(*pool.map(ade, groups(glob.glob("data/ade/*.parquet")), chunksize=1))
            for k, v in (("names", names), ("parts", parts), ("objects", objects)):
                np.save(f"{OUT}/ade_{k}.npy", np.concatenate(v))
            np.save(f"{OUT}/ade_learn.npy", np.flatnonzero(~np.concatenate(validation)))
        if which == "coco":
            for folder, name in (("coco_val", "coco_val"), ("coco_train", "coco")):
                x, boxes, ids = zip(*pool.map(coco, groups(glob.glob(f"data/{folder}/*.parquet")), chunksize=1))
                np.save(f"{OUT}/{name}.npy", np.concatenate(x))
                np.save(f"{OUT}/{name}_boxes.npy", np.array([(i, *b) for i, bs in enumerate(b for part in boxes for b in part) for b in bs], np.float64))
            np.save(f"{OUT}/coco_joints.npy", joints([i for part in ids for i in part]))
        if which == "sun":
            found = [r for r in pool.map(sun, sun_folders(), chunksize=8) if r is not None]
            for k, v in zip(("sun", "sun_depth", "sun_normal"), zip(*found)):
                np.save(f"{OUT}/{k}.npy", np.stack(v))
        if which == "vos":
            found = pool.map(vos, vos_videos(), chunksize=4)
            for k, v in zip(("vos", "vos_objects"), zip(*found)):
                np.save(f"{OUT}/{k}.npy", np.concatenate(v))
            np.save(f"{OUT}/vos_video.npy", np.concatenate([np.full(len(x), i) for i, (x, _) in enumerate(found)]))
            np.save(f"{OUT}/vos_quarter.npy", np.concatenate([np.arange(len(x)) * 4 // len(x) for x, _ in found]))
