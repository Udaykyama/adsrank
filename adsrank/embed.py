"""Tiny text embedder via random indexing over document co-occurrence.

Each word gets a sparse random "index vector"; its embedding is the sum of the
index vectors of words it co-occurs with in the same short document. Ambiguous
words end up between the clusters they appear in. Stdlib only, deterministic.
"""
import hashlib
import math
import random
from collections import defaultdict

DIM = 64


def _index_vec(word, dim=DIM, nnz=8):
    seed = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big")
    r = random.Random(seed)
    v = [0.0] * dim
    for i in r.sample(range(dim), nnz):
        v[i] = r.choice((-1.0, 1.0))
    return v


def normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    def __init__(self, docs, dim=DIM):
        self.dim = dim
        acc = defaultdict(lambda: [0.0] * dim)
        for d in docs:
            ws = d.split()
            for w in ws:
                vec = acc[w]
                for c in ws:
                    if c != w:
                        iv = _index_vec(c, dim)
                        for i in range(dim):
                            vec[i] += iv[i]
        self.words = {w: normalize(v) for w, v in acc.items()}

    def embed(self, text):
        vs = [self.words[w] for w in text.split() if w in self.words]
        if not vs:
            return [0.0] * self.dim
        s = [sum(col) for col in zip(*vs)]
        return normalize(s)
