"""Every block of a network on the pictures:   python scripts/2_features.py [network ...]      (all 36, if none is named)
-> features/<pictures>/<network>.npy [pictures, all channels], .json (channels of every block)"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersample import PICTURES
from layersample.networks import NETWORKS, load
from layersample.store import file

os.makedirs(f"features/{PICTURES}", exist_ok=True)
x = np.load(f"data/{PICTURES}.npy", mmap_mode="r")
for name in sys.argv[1:] or NETWORKS:
    f, side = load(name)
    out = []
    for i in range(0, len(x), 128):
        y = torch.from_numpy(np.array(x[i : i + 128])).cuda().permute(0, 3, 1, 2).float() / 255
        v, channels = f(F.interpolate(y, size=side, mode="bicubic", antialias=True) if side != y.shape[-1] else y)
        out.append(v.cpu().numpy())
    np.save(f"features/{PICTURES}/{file(name)}.npy", np.concatenate(out))
    json.dump(channels, open(f"features/{PICTURES}/{file(name)}.json", "w"))
    print(name, len(channels), "blocks", flush=True)
