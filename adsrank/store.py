"""Real-time user state: bounded event buffer updated on ingest, read at serve.

Ingest costs O(embedding dim); a request reads at most MAX_EVENTS items. This
is an in-process sketch of the pattern, not a distributed feature store.
"""
from collections import deque
from .features import ad_features

MAX_EVENTS = 50


class UserStateStore:
    def __init__(self, embedder, max_events=MAX_EVENTS):
        self.emb = embedder
        self.max_events = max_events
        self.state = {}

    def ingest(self, uid, t, text):
        buf = self.state.setdefault(uid, deque(maxlen=self.max_events))
        buf.append((t, self.emb.embed(text)))

    def history(self, uid):
        buf = self.state.get(uid, ())
        return [v for _, v in buf], [t for t, _ in buf]

    def rank(self, ranker, uid, now, query, ads, ad_vecs):
        q = self.emb.embed(query)
        hv, ht = self.history(uid)
        scored = [(ranker.score(ad_features(q, ad_vecs[a.aid], hv, ht, now)), a) for a in ads]
        return [a for _, a in sorted(scored, key=lambda x: -x[0])]
