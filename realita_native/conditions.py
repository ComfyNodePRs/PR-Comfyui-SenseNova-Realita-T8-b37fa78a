"""Bounded CPU cache for deterministic conditioning, scoped to one loaded model."""
from collections import OrderedDict
import hashlib

import torch


def image_key(images):
    return tuple((img.size, hashlib.sha256(img.tobytes()).digest()) for img in images)


class Conditions:
    def __init__(self, limit=128 * 2**20):
        self.limit = limit
        self.bytes = 0
        self.entries = OrderedDict()
        self.hits = 0

    def get(self, key, device):
        if key not in self.entries:
            return None
        tensors, _ = self.entries[key]
        self.entries.move_to_end(key)
        self.hits += 1
        return tuple(t.to(device) for t in tensors)

    def put(self, key, tensors):
        stored = tuple(t.detach().to("cpu", copy=True) for t in tensors)
        size = sum(t.numel() * t.element_size() for t in stored)
        if size > self.limit:
            return
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[1]
        while self.bytes + size > self.limit:
            self.bytes -= self.entries.popitem(last=False)[1][1]
        self.entries[key] = (stored, size)
        self.bytes += size
