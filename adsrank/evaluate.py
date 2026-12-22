"""Offline evaluation: AUC and NDCG@3 on held-out synthetic impressions."""
import math
import statistics
import time

from .embed import Embedder
from .features import ad_features
from .model import Ranker
from .store import UserStateStore
from .world import corpus, make_dataset

VARIANTS = {   # name -> active feature indices (see features.FEATURES)
    "query-only": [0, 1],
    "+mean history": [0, 1, 2],
    "+recency-decayed history": [0, 1, 3],
    "+query-attention history": [0, 1, 4],
    "all": [0, 1, 2, 3, 4],
}


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ndcg_at_k(scores, labels, k=3):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    dcg = sum(labels[i] / math.log2(r + 2) for r, i in enumerate(order[:k]))
    ideal = sorted(labels, reverse=True)
    idcg = sum(l / math.log2(r + 2) for r, l in enumerate(ideal[:k]))
    return dcg / idcg if idcg else None


def build_rows(imps, emb, ad_vecs):
    """Features per impression, using only events strictly before the request."""
    rows = []
    for im in imps:
        q = emb.embed(im.query)
        past = [e for e in im.user.history if e.t <= im.t]
        hv = [emb.embed(e.text) for e in past]
        ht = [e.t for e in past]
        fs = [ad_features(q, ad_vecs[a.aid], hv, ht, im.t) for a in im.ads]
        rows.append((im, fs))
    return rows


def evaluate_seed(seed, n_imps=3000):
    ads, users, imps = make_dataset(seed, n_imps=n_imps)
    # Split by user so test users are unseen at training time.
    test_uids = {u.uid for u in users if u.uid % 4 == 0}
    train = [i for i in imps if i.user.uid not in test_uids]
    test = [i for i in imps if i.user.uid in test_uids]
    emb = Embedder(corpus(ads, users, train))
    ad_vecs = {a.aid: emb.embed(a.text) for a in ads}
    tr, te = build_rows(train, emb, ad_vecs), build_rows(test, emb, ad_vecs)
    X = [f for _, fs in tr for f in fs]
    y = [c for im, _ in tr for c in im.clicks]
    out = {}
    for name, active in VARIANTS.items():
        m = Ranker(active).fit(X, y, seed=seed)
        res = {"all": [], "ambiguous": []}
        for im, fs in te:
            sc = [m.score(f) for f in fs]
            res["all"].append((sc, im.clicks))
            if im.ambiguous:
                res["ambiguous"].append((sc, im.clicks))
        row = {}
        for part, items in res.items():
            allsc = [s for sc, _ in items for s in sc]
            alllab = [l for _, lab in items for l in lab]
            nd = [n for sc, lab in items if (n := ndcg_at_k(sc, lab)) is not None]
            row[part] = (auc(allsc, alllab), statistics.mean(nd))
        out[name] = row
    return out


def run(seeds=(0, 1, 2, 3, 4), n_imps=3000):
    agg = {}
    for s in seeds:
        for name, row in evaluate_seed(s, n_imps).items():
            for part, (a, n) in row.items():
                agg.setdefault((name, part), []).append((a, n))
    lines = ["variant | subset | AUC (mean±sd) | NDCG@3 (mean±sd)", "---|---|---|---"]
    for (name, part), vals in agg.items():
        a = [v[0] for v in vals]; n = [v[1] for v in vals]
        sd = lambda x: statistics.stdev(x) if len(x) > 1 else 0.0
        lines.append(f"{name} | {part} | {statistics.mean(a):.3f}±{sd(a):.3f} | "
                     f"{statistics.mean(n):.3f}±{sd(n):.3f}")
    return "\n".join(lines)


def latency_benchmark(n_req=1000, seed=0):
    """Wall-clock time of ingest + rank on this machine (single process)."""
    ads, users, imps = make_dataset(seed, n_imps=n_req)
    emb = Embedder(corpus(ads, users, imps))
    ad_vecs = {a.aid: emb.embed(a.text) for a in ads}
    store = UserStateStore(emb)
    for u in users:
        for e in u.history:
            store.ingest(u.uid, e.t, e.text)
    m = Ranker([0, 1, 2, 3, 4]); m.w = [0.0, 1.0, 0.5, 0.5, 0.5]
    ing, rk = [], []
    for im in imps:
        t0 = time.perf_counter(); store.ingest(im.user.uid, im.t, im.query); t1 = time.perf_counter()
        store.rank(m, im.user.uid, im.t, im.query, im.ads, ad_vecs); t2 = time.perf_counter()
        ing.append((t1 - t0) * 1e3); rk.append((t2 - t1) * 1e3)
    pct = lambda x, p: sorted(x)[int(p * (len(x) - 1))]
    return {"ingest_ms_p50": pct(ing, .5), "ingest_ms_p99": pct(ing, .99),
            "rank_6_ads_ms_p50": pct(rk, .5), "rank_6_ads_ms_p99": pct(rk, .99)}
