import math
from adsrank.embed import Embedder, dot
from adsrank.evaluate import auc, ndcg_at_k, build_rows
from adsrank.features import FEATURES, ad_features, attention_pool, softmax
from adsrank.model import Ranker
from adsrank.store import UserStateStore
from adsrank.world import AMBIGUOUS, corpus, make_dataset, current_interest


def small():
    ads, users, imps = make_dataset(7, n_users=60, n_imps=300)
    emb = Embedder(corpus(ads, users, imps))
    return ads, users, imps, emb, {a.aid: emb.embed(a.text) for a in ads}


def test_dataset_deterministic():
    a = make_dataset(3, n_users=20, n_imps=50)[2]
    b = make_dataset(3, n_users=20, n_imps=50)[2]
    assert [(i.query, i.clicks) for i in a] == [(i.query, i.clicks) for i in b]


def test_embedding_groups_topics():
    ads, _, _, emb, av = small()
    autos = [a for a in ads if a.topic == "autos"]
    food = [a for a in ads if a.topic == "cooking"]
    same = dot(av[autos[0].aid], av[autos[1].aid])
    diff = dot(av[autos[0].aid], av[food[0].aid])
    assert same > diff


def test_ambiguous_word_sits_between_topics():
    _, _, _, emb, _ = small()
    j = emb.embed("jaguar")
    a = emb.embed("engine sedan hybrid")
    w = emb.embed("predator rainforest habitat")
    c = emb.embed("recipe oven bake")
    assert min(dot(j, a), dot(j, w)) > dot(j, c)


def test_softmax_sums_to_one():
    assert math.isclose(sum(softmax([1.0, 2.0, -3.0])), 1.0)


def test_attention_prefers_recent_matching_items():
    q = [1.0, 0.0]
    vecs = [[1.0, 0.0], [0.0, 1.0]]
    p = attention_pool(q, vecs, [10.0, 10.0], 10.0, tau=0.1)
    assert p[0] > p[1]


def test_features_no_history_are_zero():
    f = ad_features([1.0, 0.0], [1.0, 0.0], [], [], 0.0)
    assert len(f) == len(FEATURES) and f[2:] == [0.0, 0.0, 0.0]


def test_features_ignore_future_events():
    ads, users, imps, emb, av = small()
    im = imps[0]
    (_, fs1) = build_rows([im], emb, av)[0]
    n_before = len(im.user.history)
    from adsrank.world import Event
    im.user.history.append(Event(im.t + 100, "recipe oven bake", "cooking"))
    (_, fs2) = build_rows([im], emb, av)[0]
    im.user.history.pop()
    assert fs1 == fs2 and len(im.user.history) == n_before


def test_auc_and_ndcg_basics():
    assert auc([3, 2, 1], [1, 0, 0]) == 1.0
    assert auc([1, 2, 3], [1, 0, 0]) == 0.0
    assert ndcg_at_k([3, 2, 1], [1, 0, 0]) == 1.0
    assert ndcg_at_k([1, 2, 3], [0, 0, 0]) is None


def test_ranker_learns_separable_feature():
    X = [[1.0, v] for v in (0.9, 0.8, 0.1, 0.2) * 20]
    y = [1, 1, 0, 0] * 20
    m = Ranker([0, 1]).fit(X, y, epochs=5)
    assert m.score([1.0, 0.9]) > m.score([1.0, 0.1])


def test_store_bounded_and_ordered():
    _, _, _, emb, _ = small()
    s = UserStateStore(emb, max_events=3)
    for t in range(10):
        s.ingest(1, float(t), "engine sedan")
    _, times = s.history(1)
    assert times == [7.0, 8.0, 9.0]


def test_store_rank_matches_batch_features():
    ads, users, imps, emb, av = small()
    im = imps[0]
    s = UserStateStore(emb, max_events=1000)
    for e in im.user.history:
        if e.t <= im.t:
            s.ingest(im.user.uid, e.t, e.text)
    m = Ranker([0, 1, 2, 3, 4]); m.w = [0, 1, 1, 1, 1]
    ranked = s.rank(m, im.user.uid, im.t, im.query, im.ads, av)
    (_, fs) = build_rows([im], emb, av)[0]
    batch = sorted(zip([m.score(f) for f in fs], im.ads), key=lambda x: -x[0])
    assert [a.aid for a in ranked] == [a.aid for _, a in batch]


def test_ambiguous_impressions_include_confusable_ad():
    _, _, imps, _, _ = small()
    for im in imps:
        if im.ambiguous:
            tops = {a.topic for a in im.ads}
            word = im.query.split()[0]
            assert set(AMBIGUOUS[word]) <= tops


def test_current_interest_decays():
    _, users, _, _, _ = small()
    u = users[0]
    now = u.history[-1].t
    assert sum(current_interest(u, now + 500).values()) < sum(current_interest(u, now).values())
