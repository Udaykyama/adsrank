"""Ranking features: query match plus several ways of using user history."""
import math
from .embed import dot, normalize

FEATURES = ["bias", "q_ad", "hist_mean", "hist_decay", "hist_attn"]


def decay_weights(times, now, half_life):
    return [0.5 ** ((now - t) / half_life) for t in times]


def pool(vecs, weights):
    if not vecs:
        return None
    dim = len(vecs[0])
    s = [0.0] * dim
    for v, w in zip(vecs, weights):
        for i in range(dim):
            s[i] += w * v[i]
    return normalize(s)


def softmax(xs):
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    z = sum(es)
    return [e / z for e in es]


def attention_pool(q, vecs, times, now, tau=0.25, half_life=72.0):
    """Query- and recency-conditioned attention over history item vectors."""
    logits = [dot(q, v) / tau + math.log(w + 1e-9)
              for v, w in zip(vecs, decay_weights(times, now, half_life))]
    return pool(vecs, softmax(logits))


def ad_features(q, ad_vec, hist_vecs, hist_times, now, half_life=72.0):
    """Returns a vector aligned with FEATURES. No history -> history features 0."""
    f = [1.0, dot(q, ad_vec), 0.0, 0.0, 0.0]
    if hist_vecs:
        f[2] = dot(pool(hist_vecs, [1.0] * len(hist_vecs)), ad_vec)
        f[3] = dot(pool(hist_vecs, decay_weights(hist_times, now, half_life)), ad_vec)
        f[4] = dot(attention_pool(q, hist_vecs, hist_times, now, half_life=half_life), ad_vec)
    return f
