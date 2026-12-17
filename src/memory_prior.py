"""Evidence from the training reviews of candidates that are training products.

About 53% of the test targets are training products. For such a candidate we have
five other reviews of the same product (its training instance), so two extra signals
exist: (1) how similar the query is to those reviews (bi-encoder cosine) and (2) how
close in time the reviews are (median timestamps; a product's reviews cluster in time).

Validation cannot measure this directly (no validation target is another training
product), so a proxy is built: in a random 53% of the validation queries the 5 reviews
are split into a 3-review query and a 2-review "training instance" of the gold product;
other training products in the list get 2 of their training reviews. A logistic model
on [logit(fusion prob), is-training-product, its similarity / time features] is fitted
on the proxy (5-fold CV over queries) and applied to test, where the query has 5
reviews and the training instance 5 (`--test-mode full`) or, to match the proxy
exactly, 3 and 2 (`--test-mode matched`).
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from transformers import AutoTokenizer

from bm25 import write_submission
from rerank import BASE_MODEL, BiEncoder, encode_texts, read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k

DAY = 86400 * 1000


def med_t(reviews):
    return float(np.median([r["timestamp"] for r in reviews])) / DAY


def join(reviews):
    return " ".join(r["text"] for r in reviews)


def build(queries, lists, memory, enc, enc2=None):
    """queries: list of review lists; memory: dict item -> review list (training instance).
    Returns the seen flag (n, k) and per-candidate features (n, k, F) for training products:
    cosine of the joined texts, max cosine over review pairs, log1p of the gap between
    median timestamps, of the smallest gap between any two reviews, share of query reviews
    inside the memory's time span (+-30 days), |mean rating difference|."""
    n, k = len(lists), len(lists[0])
    seen = np.zeros((n, k), bool)
    pairs, where = [], []
    for i, l in enumerate(lists):
        for j, d in enumerate(l):
            if d in memory:
                seen[i, j] = True
                pairs.append(d)
                where.append((i, j))
    items = sorted(set(pairs))
    pos = {d: x for x, d in enumerate(items)}
    q_emb = enc([join(q) for q in queries])
    m_emb = enc([join(memory[d]) for d in items])
    nq, nm = len(queries[0]), len(memory[items[0]])
    q_rev = enc([r["text"] for q in queries for r in q]).reshape(n, nq, -1)
    m_rev = enc([r["text"] for d in items for r in memory[d]]).reshape(len(items), nm, -1)
    qts = np.array([[r["timestamp"] / DAY for r in q] for q in queries])
    mts = np.array([[r["timestamp"] / DAY for r in memory[d]] for d in items])
    qr = np.array([np.mean([r["rating"] for r in q]) for q in queries])
    mr = np.array([np.mean([r["rating"] for r in memory[d]]) for d in items])
    w = np.array(where)
    a, b = w[:, 0], np.array([pos[d] for d in pairs])
    F = np.zeros((n, k, 6), np.float32)
    F[a, w[:, 1], 0] = np.einsum("nh,nh->n", q_emb[a], m_emb[b])
    for x in range(0, len(a), 20000):
        sl = slice(x, x + 20000)
        F[a[sl], w[sl, 1], 1] = np.einsum("nqh,nmh->nqm", q_rev[a[sl]], m_rev[b[sl]]).reshape(len(a[sl]), -1).max(1)
    F[a, w[:, 1], 2] = np.log1p(np.abs(np.median(qts[a], 1) - np.median(mts[b], 1)))
    gap = np.abs(qts[a][:, :, None] - mts[b][:, None, :]).reshape(len(a), -1).min(1)
    F[a, w[:, 1], 3] = np.log1p(gap)
    lo, hi = mts[b].min(1, keepdims=True) - 30, mts[b].max(1, keepdims=True) + 30
    F[a, w[:, 1], 4] = ((qts[a] >= lo) & (qts[a] <= hi)).mean(1)
    F[a, w[:, 1], 5] = np.abs(qr[a] - mr[b])
    if enc2 is not None:                 # same two cosines with the review-group encoder
        G = np.zeros((n, k, 2), np.float32)
        qe, me = enc2([join(q) for q in queries]), enc2([join(memory[d]) for d in items])
        G[a, w[:, 1], 0] = np.einsum("nh,nh->n", qe[a], me[b])
        qr2 = enc2([r["text"] for q in queries for r in q]).reshape(n, nq, -1)
        mr2 = enc2([r["text"] for d in items for r in memory[d]]).reshape(len(items), nm, -1)
        for x in range(0, len(a), 20000):
            sl = slice(x, x + 20000)
            G[a[sl], w[sl, 1], 1] = np.einsum("nqh,nmh->nqm", qr2[a[sl]], mr2[b[sl]]).reshape(len(a[sl]), -1).max(1)
        F = np.concatenate([F, G], -1)
    return seen, F


def feats(P, seen, F, extra=None, interact=False):
    """extra: optional (mask, G) with memory cross-encoder channels on the masked entries.
    interact: also the products of logit(p) with the training-product features."""
    lp = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
    s = seen.astype(np.float32)
    cnt = s.sum(1, keepdims=True)
    out = [lp, s]
    for c in range(F.shape[-1]):
        x = F[..., c]
        mu = (x * s).sum(1, keepdims=True) / np.maximum(cnt, 1)
        out += [s * x, s * (x - mu)]          # value and value relative to the query's other training products
        if interact:
            out.append(lp * s * (x - mu))
    if interact:
        out.append(lp * s)
    if extra is not None:
        mk, G = extra
        mk = mk.astype(np.float32)
        mc = mk.sum(1, keepdims=True)
        out.append(mk)
        for c in range(G.shape[-1]):
            x = G[..., c]
            mu = (x * mk).sum(1, keepdims=True) / np.maximum(mc, 1)
            out += [mk * x, mk * (x - mu)]
    return np.stack(out, -1)


def top_mask(P, seen, K):
    rank = np.argsort(np.argsort(-P, 1, kind="stable"), 1)
    return seen & (rank < K)


def cached(path, fn):
    if path is not None and Path(path).exists():
        return np.load(path)
    G = fn()
    if path is not None:
        np.save(path, G)
    return G


def make(args):
    if args.model == "lr":
        return LogisticRegression(C=args.C, max_iter=2000)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0, random_state=42)


def score(m, X):
    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def top10(lists, scores):
    return [[l[j] for j in np.argsort(-s, kind="stable")[:10]] for l, s in zip(lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default="outputs/ltr58")
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--seen-rate", type=float, default=0.53, help="share of targets that are training products")
    p.add_argument("--test-mode", choices=["full", "matched", "avg"], default="full")
    p.add_argument("--draws", type=int, default=8, help="random 3+2 review subsets averaged in --test-mode avg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--model", choices=["lr", "gbm"], default="lr")
    p.add_argument("--use", nargs="*", type=int, default=None, help="indices of the memory features to use")
    p.add_argument("--save-scores", default=None)
    p.add_argument("--mem-ckpt", default=None, help="review-group encoder (mem_encoder.py) for two extra cosines")
    p.add_argument("--ce-ckpt", default=None, help="review-pair cross-encoder (memory_ce.py)")
    p.add_argument("--ce-k", type=int, default=50, help="score training products in the top-K of the fusion")
    p.add_argument("--ce-cache", default=None, help="prefix for cached cross-encoder features")
    p.add_argument("--ce-use", nargs="*", type=int, default=None, help="cross-encoder channels to use (0 mean, 1 max, 2 mean of max)")
    p.add_argument("--proxy-draws", type=int, default=1, help="proxies with random review splits used for training")
    p.add_argument("--interact", action="store_true", help="add logit(p) x feature products")
    p.add_argument("--submit", type=Path, default=None)
    args = p.parse_args()
    rng = random.Random(42)

    train, test = load_train(), load_test()
    val, rest = train[-2000:], train[:-2000]
    gold = [t["item_id"] for t in val]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    P = np.load(f"{args.probs}_val.npy")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).cuda()
    model.load_state_dict(torch.load("outputs/ft_long.pt", map_location="cuda"))
    enc = lambda xs: encode_texts(model, tok, xs, "cuda", 512).float().cpu().numpy()
    enc2 = None
    if args.mem_ckpt:
        model2 = BiEncoder(BASE_MODEL).cuda()
        model2.load_state_dict(torch.load(args.mem_ckpt, map_location="cuda"))
        enc2 = lambda xs: encode_texts(model2, tok, xs, "cuda", 512).float().cpu().numpy()

    def proxy(rng, shuffle):
        """2 training reviews for every other training product, own memory for seen_rate of golds.
        shuffle=False keeps the first 3 reviews as the query (the fixed evaluation proxy)."""
        mem2 = {t["item_id"]: rng.sample(t["reviews"], 2) for t in rest}
        gold_seen = np.array([rng.random() < args.seen_rate for _ in val])
        revs = [rng.sample(t["reviews"], len(t["reviews"])) if shuffle else t["reviews"] for t in val]
        queries = [r[:3] for r in revs]
        seen_v, F_v = build(queries, val_l, mem2, enc, enc2)
        # the gold's own memory (reviews 4-5) is only used for the gold entry of its own query
        own = {t["item_id"]: r[3:] for t, r in zip(val, revs)}
        _, F_own = build(queries, val_l, own, enc, enc2)
        for i, (t, l) in enumerate(zip(val, val_l)):
            for j, d in enumerate(l):
                if d == t["item_id"]:
                    seen_v[i, j] = gold_seen[i]
                    F_v[i, j] = F_own[i, j] if gold_seen[i] else 0.0
        return mem2, gold_seen, queries, own, seen_v, F_v

    mem2, gold_seen, queries, own, seen_v, F_v = proxy(rng, False)
    use = list(range(F_v.shape[-1])) if args.use is None else args.use
    ce_use = [0, 1, 2] if args.ce_use is None else args.ce_use
    ext_v = None
    if args.ce_ckpt:
        from memory_ce import ce_feats, load_scorer
        scorer = load_scorer(args.ce_ckpt)
        mask_v = top_mask(P, seen_v, args.ce_k)
        gi = {i: t["item_id"] for i, t in enumerate(val)}
        mem_of = lambda i, d: own[d] if d == gi[i] else mem2[d]
        G_v = cached(f"{args.ce_cache}_val.npy" if args.ce_cache else None,
                     lambda: ce_feats(queries, val_l, mask_v, mem_of, scorer))
        ext_v = (mask_v, G_v[..., ce_use])
    X = feats(P, seen_v, F_v[..., use], ext_v, args.interact)
    y = np.array([[d == g for d in l] for l, g in zip(val_l, gold)], dtype=np.int8)
    n, k, f = X.shape
    # extra random proxies (other review splits / memories) only add training rows
    extra = []
    for d in range(1, args.proxy_draws):
        _, _, _, _, sd, Fd = proxy(random.Random(1000 + d), True)
        extra.append(feats(P, sd, Fd[..., use], None, args.interact))
    Xtr = lambda idx: np.concatenate([X[idx]] + [e[idx] for e in extra]).reshape(-1, f)
    ytr = lambda idx: np.concatenate([y[idx]] * (1 + len(extra))).reshape(-1)
    has = np.array([g in l for l, g in zip(val_l, gold)])
    print(f"[proxy] golds marked as training products: {gold_seen.mean():.3f}; "
          f"top-{k} candidates that are training products: {seen_v.mean():.3f}")

    base = recall_at_k(top10(val_l, P), gold, 10)
    oof = np.zeros((n, k))
    for tr_i, te_i in KFold(5, shuffle=True, random_state=42).split(np.arange(n)):
        m = make(args).fit(Xtr(tr_i), ytr(tr_i))
        oof[te_i] = score(m, X[te_i].reshape(-1, f)).reshape(len(te_i), k)
    r = recall_at_k(top10(val_l, oof), gold, 10)
    gs = np.array(gold_seen)
    rs = lambda S, msk: recall_at_k([x for x, b in zip(top10(val_l, S), msk) if b], [g for g, b in zip(gold, msk) if b], 10)
    print(f"[proxy] R@10 fusion only {base:.4f} -> with training-review evidence {r:.4f}")
    print(f"[proxy]   gold is a training product: {rs(P, gs):.4f} -> {rs(oof, gs):.4f}; "
          f"not: {rs(P, ~gs):.4f} -> {rs(oof, ~gs):.4f}")
    if args.save_scores:   # out-of-fold proxy scores, to compare and combine runs on the same proxy
        np.save(f"{args.save_scores}_val_oof.npy", oof.astype(np.float32))
    m = make(args).fit(Xtr(np.arange(n)), ytr(np.arange(n)))
    if args.model == "lr":
        print("[coef]", np.round(m.coef_[0], 3), "b", np.round(m.intercept_, 3))

    if args.submit:
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:args.k] for t in test]
        Pt = np.load(f"{args.probs}_test.npy")
        if args.test_mode == "full":
            draws = [([t["reviews"] for t in test], {t["item_id"]: t["reviews"] for t in train})]
        else:
            nd = 1 if args.test_mode == "matched" else args.draws
            draws = [([rng.sample(t["reviews"], 3) for t in test],
                      {t["item_id"]: rng.sample(t["reviews"], 2) for t in train}) for _ in range(nd)]
        St = 0
        for q, memory in draws:
            seen_t, F_t = build(q, test_l, memory, enc, enc2)
            ext_t = None
            if args.ce_ckpt:
                mask_t = top_mask(Pt, seen_t, args.ce_k)
                G_t = cached(f"{args.ce_cache}_test_{args.test_mode}.npy" if args.ce_cache and len(draws) == 1 else None,
                             lambda: ce_feats(q, test_l, mask_t, lambda i, d: memory[d], scorer))
                ext_t = (mask_t, G_t[..., ce_use])
            St = St + score(m, feats(Pt, seen_t, F_t[..., use], ext_t, args.interact).reshape(-1, f)).reshape(len(test), k) / len(draws)
        if args.save_scores:
            np.save(f"{args.save_scores}_test.npy", St.astype(np.float32))
        a, b = top10(test_l, Pt), top10(test_l, St)
        top1_seen = np.mean([seen_t[i, test_l[i].index(b[i][0])] for i in range(len(test))])
        print(f"[test] top-1 is a training product: {top1_seen:.3f}; top-10 sets changed "
              f"{np.mean([set(x) != set(z) for x, z in zip(a, b)]):.3f}")
        write_submission(args.submit, [t["query_id"] for t in test], b, k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
