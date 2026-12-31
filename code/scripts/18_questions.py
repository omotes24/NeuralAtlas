"""The same network sees the same 100,000 images in the same way, and only the question is changed (Section 6.3, Figure 6d, Table 14, Appendix L)

python scripts/18_questions.py images <folder with one folder of JPEG files for each of the 1,000 classes of ImageNet>
                                                    writes  data/questions/{x, names, meaning_10, meaning_1000, meaning_10000, looks_1000, teacher}.npy
python scripts/18_questions.py train names          writes  nets/questions/names.pt, untrained.pt;   the names of the questions are in unimodal/questions.py
python scripts/18_questions.py measure              reads   data/ade.npy, data/ade_labels.npz (scripts/1_images.py ade)
                                                    writes  tables/questions.npz: <question> = ln d' [2 halves, 8 blocks, pairs of classes]
One training takes about 8 minutes and 9 GB on a card with 11 GB.  scripts/recompute.py compares the directions with the common way."""

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unimodal.questions import Question, ResNet18
from unimodal.separability import Separability
from unimodal.tasks import groups, rate

IMAGES, SHOWS, BATCH, dev, D = 100_000, 2_000_000, 256, "cuda", "data/questions"


def kmeans(z, number, steps=40):
    """groups of similar rows;  a group that has become empty starts again at a random row"""
    g = torch.Generator(dev).manual_seed(0)
    c = z[torch.randperm(len(z), device=dev, generator=g)[:number]].clone()
    for _ in range(steps):
        a = torch.cat([torch.cdist(q, c).argmin(1) for q in z.split(5000)])
        n = torch.bincount(a, minlength=number)
        c = torch.zeros_like(c).index_add_(0, a, z) / n.clamp_min(1)[:, None]
        if (n == 0).any():
            c[n == 0] = z[torch.randint(0, len(z), (int((n == 0).sum()),), device=dev, generator=g)]
    return a.cpu().numpy()


def square(path, side=256):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    k = side / min(im.size)
    im = im.resize(tuple(max(side, round(v * k)) for v in im.size), Image.BICUBIC)
    left, top = (im.size[0] - side) // 2, (im.size[1] - side) // 2
    return np.asarray(im.crop((left, top, left + side, top + side)))


def images(root):
    from multiprocessing import Pool

    import timm

    folders = sorted(d for d in os.listdir(root) if os.path.isdir(f"{root}/{d}"))
    files = [(f"{root}/{c}/{f}", k) for k, c in enumerate(folders) for f in sorted(os.listdir(f"{root}/{c}")) if f.lower().endswith((".jpeg", ".jpg"))]
    files = [files[i] for i in np.sort(np.random.default_rng(0).permutation(len(files))[:IMAGES])]
    net = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, img_size=168).to(dev).eval()
    mean, sd = (torch.tensor(v, device=dev)[None, :, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    x, meaning, looks = [], [], []
    with Pool() as pool, torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        for i in range(0, len(files), 100):
            y = torch.from_numpy(np.stack(pool.map(square, [f for f, _ in files[i : i + 100]]))).to(dev).permute(0, 3, 1, 2).float()
            x.append(F.avg_pool2d(y, 2).round().byte().permute(0, 2, 3, 1).cpu().numpy())
            looks.append(F.avg_pool2d(y, 16).flatten(1))
            meaning.append(net((F.interpolate(y / 255, 168, mode="bilinear", antialias=True) - mean) / sd).float())
    meaning, looks = F.normalize(torch.cat(meaning), dim=1), torch.cat(looks)
    looks = (looks - looks.mean(0)) / looks.std()
    os.makedirs(D, exist_ok=True)
    np.save(f"{D}/x.npy", np.concatenate(x))
    np.save(f"{D}/names.npy", np.array([k for _, k in files]))
    np.save(f"{D}/teacher.npy", meaning.half().cpu().numpy())
    for name, z, number in (("meaning", meaning, 10), ("meaning", meaning, 1000), ("meaning", meaning, 10000), ("looks", looks, 1000)):
        np.save(f"{D}/{name}_{number}.npy", kmeans(z, number))


def answers(name, n):
    """the answers that belong to the images themselves"""
    draw = lambda seed: torch.Generator().manual_seed(seed)
    if name in ("self", "self_near", "turn", "side", "tint", "blur"):
        return None
    if name == "teacher" or os.path.exists(f"{D}/{name}.npy"):
        return torch.from_numpy(np.load(f"{D}/{name}.npy"))
    kind, number = name.split("_")
    if kind == "random":
        return torch.randint(0, int(number), (n,), generator=draw(1))
    names = torch.from_numpy(np.load(f"{D}/names.npy")).long()
    if kind == "mixed":
        return (torch.randperm(1000, generator=draw(3)) % int(number))[names]
    return torch.where(torch.rand(n, generator=draw(4)) < int(number) / 100, torch.randint(0, 1000, (n,), generator=draw(1)), names)  # noisy


def train(name, shows=SHOWS):
    start, shows = time.time(), float(shows)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    x = torch.from_numpy(np.load(f"{D}/x.npy")).to(dev)
    net = ResNet18().to(dev, memory_format=torch.channels_last)
    question = Question(name, answers(name, len(x))).to(dev)
    os.makedirs("nets/questions", exist_ok=True)
    if not os.path.exists("nets/questions/untrained.pt"):
        torch.save(net.state_dict(), "nets/questions/untrained.pt")
    optimizer = torch.optim.SGD(groups([net, question], 1e-4), lr=0.1, momentum=0.9, nesterov=True)
    scaler, steps, order = torch.amp.GradScaler(dev), int(shows / BATCH), torch.empty(0, dtype=torch.long)
    for k in range(1, steps + 1):
        if len(order) < BATCH:
            order = torch.randperm(len(x), device=dev)
        i, order = order[:BATCH], order[BATCH:]
        for g in optimizer.param_groups:
            g["lr"] = rate(k, steps, 0.1)
        seen, right = question.view(x[i], i)
        with torch.autocast(dev, dtype=torch.float16):
            loss, share = question(net.layers(seen.to(memory_format=torch.channels_last))[-1], right)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if k % max(1, steps // 10) == 0:
            print(f"{name}  {k * BATCH} images shown, loss {float(loss):.3f}, right {100 * float(share):.0f} %  {time.time() - start:.0f} s", flush=True)
    torch.save(net.state_dict(), f"nets/questions/{name}.pt")


@torch.no_grad()
def measure():
    x = np.load("data/ade.npy", mmap_mode="r")
    separability = Separability(dict(np.load("data/ade_labels.npz")), device=dev)
    out = {"ends": separability.ends}
    os.makedirs("tables", exist_ok=True)
    for f in sorted(os.listdir("nets/questions")):
        net = ResNet18().to(dev).eval()
        net.load_state_dict(torch.load(f"nets/questions/{f}", map_location=dev, weights_only=True))
        h = []
        with torch.autocast(dev, dtype=torch.float16):
            for i in range(0, len(x), 128):
                y = torch.from_numpy(np.array(x[i : i + 128])).to(dev).permute(0, 3, 1, 2).float()
                h.append([q.float() for q in net.layers(F.interpolate(y, size=112, mode="bicubic", antialias=True).clamp(0, 255) / 127.5 - 1)])
        out[f[:-3]] = np.stack([separability(torch.cat([q[l] for q in h])) for l in range(8)], 1)
        np.savez("tables/questions.npz", **out)
        print(f[:-3], flush=True)


if __name__ == "__main__":
    {"images": images, "train": train, "measure": measure}[sys.argv[1]](*sys.argv[2:])
