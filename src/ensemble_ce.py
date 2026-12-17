"""Fuse several cross-encoders (saved scores) with the bi-encoder ranking.

All score files must be computed on the same candidate lists (top-`k` of
--cand). Each cross-encoder ranking and the bi-encoder ranking are combined by
weighted RRF; the weights are chosen on the validation split.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

from bm25 import write_submission
from fuse import rrf
from rerank import read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def ranked(lists, scores):
    return [[l[j] for j in np.argsort(-s)] for l, s in zip(lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long")
    p.add_argument("--scores", nargs="+", default=["outputs/ce_512_long", "outputs/ce_v10_long"],
                   help="prefixes of *_val.npy / *_test.npy; the first one has weight 1")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--submit", type=Path, default=Path("submissions/ensemble_ce.csv"))
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--weights", nargs="+", type=float, default=None, help="fixed weights (skip the grid)")
    args = p.parse_args()

    train, test = load_train(), load_test()
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    test_l = [cand_te[t["query_id"]][:args.k] for t in test]
    val_r = [ranked(val_l, np.load(f"{s}_val.npy")) for s in args.scores]

    grid = [0.0, 0.5, 1.0]
    if args.weights:
        candidates = [args.weights]
    else:
        candidates = [[1.0, *ws, w_bi] for ws in itertools.product(grid, repeat=len(args.scores) - 1)
                      for w_bi in (0.5, 1.0)]
    best = (-1.0, None)
    for weights in candidates:
        r = recall_at_k(rrf([*val_r, val_l], weights, k=args.rrf_k), gold, 10)
        print(f"[val] weights={weights}  R@10={r:.4f}")
        if r > best[0]:
            best = (r, weights)
    print(f"[best] weights={best[1]}  rrf-k={args.rrf_k}  R@10={best[0]:.4f}")

    test_r = [ranked(test_l, np.load(f"{s}_test.npy")) for s in args.scores]
    preds = rrf([*test_r, test_l], best[1], k=args.rrf_k)
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
