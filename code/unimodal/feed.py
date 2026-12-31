"""Batches of the images of ImageNet, read while the network learns from the batches before (scripts/5_imagenet.py writes the files)."""

import threading

import numpy as np
import torch


def part(folder, i):
    """images (uint8 [n, 128, 128, 3], left on the disk) and classes of file i"""
    return np.load(f"{folder}/x_{i:02d}.npy", mmap_mode="r"), torch.from_numpy(np.load(f"{folder}/y_{i:02d}.npy").astype(np.int64))


def batches(folder, files, size, dev="cuda", together=2):
    """batches without end: files in a new order in every round, two at a time on the card, mixed;  the next two are read while the present ones are used"""
    order, box, ready, free = np.random.RandomState(11), [], threading.Semaphore(0), threading.Semaphore(1)

    def read():
        while True:
            for g in np.array_split(order.permutation(files), max(1, files // together)):
                parts = [part(folder, i) for i in g]
                parts = torch.from_numpy(np.concatenate([x for x, _ in parts])), torch.cat([y for _, y in parts])
                free.acquire()
                box.append(parts)
                ready.release()

    threading.Thread(target=read, daemon=True).start()
    while True:
        ready.acquire()
        x, y = (v.to(dev) for v in box.pop())
        free.release()
        for i in torch.randperm(len(x), device=dev).split(size):
            if len(i) == size:
                yield x[i], y[i]
        del x, y
