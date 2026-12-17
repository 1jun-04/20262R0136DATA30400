"""Try other ways of pooling the five per-review logits of review_ce.py.

Reads the raw (n, k, 5) logits saved by review_ce.py (*_val_raw.npy /
*_test_raw.npy), pools them with mean / max / logsumexp / top-m mean, fuses the
result with the bi-encoder ranking by RRF and keeps the best setting on val.
"""
import argparse
from pathlib import Path

import numpy as np

from bm25 import write_submission
from fuse import rrf
from rerank import read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def pool(raw, how):
    raw = raw.astype(np.float32)
    if how == "mean":
        return raw.mean(-1)
    if how == "max":
        return raw.max(-1)
    if how.startswith("lse"):        # lse<t>: temperature t
        t = float(how[3:])
        m = raw.max(-1, keepdims=True)
        return (m + t * np.log(np.exp((raw - m) / t).sum(-1, keepdims=True)))[..., 0]
    if how.startswith("top"):        # top<m>: mean of the m largest logits
        m = int(how[3:])
        return np.sort(raw, -1)[..., -m:].mean(-1)
    raise ValueError(how)


def ranked(lists, scores):
    return [[l[j] for j in np.argsort(-s)] for l, s in zip(lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long")
    p.add_argument("--raw", required=True, help="prefix of *_val_raw.npy / *_test_raw.npy")
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--submit", type=Path, default=None)
    args = p.parse_args()

    train, test = load_train(), load_test()
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]
    raw_val = np.load(f"{args.raw}_val_raw.npy")
    k = raw_val.shape[1]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    val_l = [cand_tr[t["query_id"]][:k] for t in val]

    best = (-1.0, None)
    for how in ("mean", "max", "lse0.5", "lse1", "lse2", "top2", "top3", "top4"):
        r_ce = ranked(val_l, pool(raw_val, how))
        for w in (0.5, 1.0):
            r = recall_at_k(rrf([r_ce, val_l], [1.0, w], top=10), gold, 10)
            print(f"[val] pool={how:<7} w_bi={w}  R@10={r:.4f}")
            if r > best[0]:
                best = (r, (how, w))
    print(f"[best] pool={best[1][0]} w_bi={best[1][1]}  R@10={best[0]:.4f}")

    if args.submit:
        how, w = best[1]
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:k] for t in test]
        s = pool(np.load(f"{args.raw}_test_raw.npy"), how)
        np.save(f"{args.raw}_{how}_test.npy", s)
        np.save(f"{args.raw}_{how}_val.npy", pool(raw_val, how))
        preds = rrf([ranked(test_l, s), test_l], [1.0, w], top=10)
        write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
