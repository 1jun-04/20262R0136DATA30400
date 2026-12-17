"""Combine training-review evidence scores of several runs (memory_prior.py --save-scores).

Weights are chosen on the out-of-fold proxy scores (<prefix>_val_oof.npy), then the same
weighted sum of the test scores (<prefix>_test.npy) gets the one-target-per-product cap.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np

from bm25 import write_submission
from rerank import read_candidates
from unique_cap import cap, top10
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--weights", nargs="*", type=float, default=None, help="fixed weights (default: grid search)")
    p.add_argument("--submit", type=Path, default=None)
    args = p.parse_args()

    train, test = load_train(), load_test()
    val = train[-2000:]
    gold = [t["item_id"] for t in val]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    V = [np.load(f"{r}_val_oof.npy").astype(np.float64) for r in args.runs]
    r10 = lambda S: recall_at_k(top10(val_l, S), gold, 10)
    for r, S in zip(args.runs, V):
        print(f"[run] {r}: proxy R@10 {r10(S):.4f}")

    if args.weights is None:
        best = (-1, None)
        for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(V) - 1):
            if sum(w) > 1 + 1e-9:
                continue
            w = list(w) + [1 - sum(w)]
            s = r10(sum(a * S for a, S in zip(w, V)))
            if s > best[0]:
                best = (s, w)
        print(f"[grid] best weights {np.round(best[1], 2).tolist()}: proxy R@10 {best[0]:.4f}")
        w = best[1]
    else:
        w = args.weights
    Sv = sum(a * S for a, S in zip(w, V))
    print(f"[proxy] weights {w}: R@10 {r10(Sv):.4f}, with cap {r10(cap(val_l, 1 / (1 + np.exp(-Sv)), 10, 0.95)):.4f}")

    if args.submit:
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:args.k] for t in test]
        St = sum(a * np.load(f"{r}_test.npy").astype(np.float64) for a, r in zip(w, args.runs))
        Q = cap(test_l, 1 / (1 + np.exp(-St)), 10, 0.95)
        write_submission(args.submit, [t["query_id"] for t in test], top10(test_l, Q), k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
