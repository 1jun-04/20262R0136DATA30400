"""Learned fusion of the cross-encoders (learning to rank on the validation split).

RRF only looks at ranks. Here every (query, candidate) pair gets features from
each cross-encoder (per-query z-scored logit, rank, and for models with saved
per-review logits also the max / min / std over the five reviews) plus the
bi-encoder rank, and a pointwise model predicts whether the candidate is the
gold product. The cross-encoders never saw the validation queries, so their
validation scores are out-of-sample; the fusion model is evaluated by 5-fold
cross-validation over validation queries and refit on all of them for test.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from bm25 import write_submission
from fuse import rrf
from rerank import read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def zq(x):
    """z-score within each query (row)."""
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def rank_of(x):
    """0-based rank of every candidate within its query (0 = best)."""
    return np.argsort(np.argsort(-x, 1), 1)


def features(prefixes, split, k, extra=()):
    feats = []
    for e in extra:                      # outputs/<name>_<split>.npy, shape (n, k, c)
        x = np.load(f"outputs/{e}_{split}.npy")[:, :k].astype(np.float32)
        for c in range(x.shape[-1]):
            feats += [zq(x[..., c]), x[..., c]]
    for p in prefixes:
        s = np.load(f"{p}_{split}.npy")[:, :k].astype(np.float32)
        feats += [zq(s), np.log1p(rank_of(s))]
        raw = Path(f"{p}_{split}_raw.npy")
        if raw.exists():
            r = np.load(raw)[:, :k].astype(np.float32)
            feats += [zq(r.max(-1)), zq(r.min(-1)), r.std(-1)]
    n = feats[0].shape[0]
    bi = np.broadcast_to(np.arange(k, dtype=np.float32), (n, k))
    feats += [np.log1p(bi), 1.0 / (61.0 + bi)]
    return np.stack(feats, -1)          # (n, k, f)


def top10(lists, scores):
    return [[l[j] for j in np.argsort(-s)[:10]] for l, s in zip(lists, scores)]


def make(model, C=1.0):
    if model == "lr":
        return LogisticRegression(C=C, max_iter=2000)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0, random_state=42)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--model", choices=["lr", "gbm"], default="gbm")
    p.add_argument("--rrf-weights", nargs="+", type=float, default=None,
                   help="baseline RRF weights (one per score file, then bi)")
    p.add_argument("--extra", nargs="*", default=[], help="extra feature files outputs/<name>_<split>.npy")
    p.add_argument("--C", type=float, default=1.0, help="inverse L2 strength of the logistic regression")
    p.add_argument("--save-probs", default=None, help="prefix: saves <prefix>_val.npy (out-of-fold) and _test.npy")
    p.add_argument("--submit", type=Path, default=None)
    args = p.parse_args()

    train, test = load_train(), load_test()
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    X = features(args.scores, "val", args.k, args.extra)
    y = np.array([[d == g for d in l] for l, g in zip(val_l, gold)], dtype=np.int8)
    n, k, f = X.shape
    print(f"[data] {n} queries x {k} candidates, {f} features, gold in top-{k}: {y.any(1).mean():.3f}")

    if args.rrf_weights:
        lists = [[[l[j] for j in np.argsort(-row)] for l, row in zip(val_l, np.load(f"{s}_val.npy")[:, :args.k])]
                 for s in args.scores]
        base = recall_at_k(rrf([*lists, val_l], args.rrf_weights, top=10), gold, 10)
        print(f"[rrf] weights={args.rrf_weights}  R@10={base:.4f}")

    oof = np.zeros((n, k), dtype=np.float32)
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=42).split(np.arange(n))):
        scaler = StandardScaler().fit(X[tr].reshape(-1, f))
        m = make(args.model, args.C).fit(scaler.transform(X[tr].reshape(-1, f)), y[tr].reshape(-1))
        oof[te] = m.predict_proba(scaler.transform(X[te].reshape(-1, f)))[:, 1].reshape(len(te), k)
    r10 = recall_at_k(top10(val_l, oof), gold, 10)
    print(f"[cv] model={args.model}  5-fold R@10={r10:.4f}")
    if args.save_probs:
        np.save(f"{args.save_probs}_val.npy", oof)

    if args.submit:
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:args.k] for t in test]
        Xt = features(args.scores, "test", args.k, args.extra)
        scaler = StandardScaler().fit(X.reshape(-1, f))
        m = make(args.model, args.C).fit(scaler.transform(X.reshape(-1, f)), y.reshape(-1))
        st = m.predict_proba(scaler.transform(Xt.reshape(-1, f)))[:, 1].reshape(len(test), k)
        if args.save_probs:
            np.save(f"{args.save_probs}_test.npy", st.astype(np.float32))
        write_submission(args.submit, [t["query_id"] for t in test], top10(test_l, st), k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
