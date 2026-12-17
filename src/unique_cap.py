"""Post-processing that uses the fact that each product is the target of at most one query.

Every training product appears in exactly one training instance, so the same is
assumed within a split. The fusion probabilities P (queries x candidates) are
alternately normalised per query (each query has one target, found in the list with
probability `row_mass`) and capped per product (summed over all queries of the split
a product's probability may not exceed 1), Sinkhorn style. Candidates are then
re-ranked by the adjusted probabilities.
"""
import argparse
from pathlib import Path

import numpy as np

from bm25 import write_submission
from rerank import read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def cap(lists, P, iters, row_mass, power=1.0):
    items = {d: j for j, d in enumerate(sorted({d for l in lists for d in l}))}
    col = np.array([[items[d] for d in l] for l in lists])
    Q = P.astype(np.float64) ** power
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdims=True) * row_mass
        s = np.bincount(col.ravel(), weights=Q.ravel(), minlength=len(items))
        Q = Q / np.maximum(s[col], 1.0)
    return Q


def top10(lists, scores):
    return [[l[j] for j in np.argsort(-s, kind="stable")[:10]] for l, s in zip(lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default="outputs/ltr58")
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--row-mass", type=float, default=0.95)
    p.add_argument("--scores", default=None, help="test logits <prefix>_test.npy (memory_prior.py); skips validation")
    p.add_argument("--submit", type=Path, default=None)
    args = p.parse_args()
    if args.scores:
        test = load_test()
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:args.k] for t in test]
        S = np.load(f"{args.scores}_test.npy").astype(np.float64)
        Q = cap(test_l, 1 / (1 + np.exp(-S)), args.iters, args.row_mass)
        write_submission(args.submit, [t["query_id"] for t in test], top10(test_l, Q), k=10)
        print(f"[save] {args.submit}")
        return

    train, test = load_train(), load_test()
    val = train[-2000:]
    gold = [t["item_id"] for t in val]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    P = np.load(f"{args.probs}_val.npy")
    print(f"[val] no cap  R@10={recall_at_k(top10(val_l, P), gold, 10):.4f}")
    for it in (1, 3, 10, 30):
        for rm in (0.5, 0.95):
            r = recall_at_k(top10(val_l, cap(val_l, P, it, rm)), gold, 10)
            print(f"[val] iters={it} row_mass={rm}  R@10={r:.4f}")

    if args.submit:
        cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
        test_l = [cand_te[t["query_id"]][:args.k] for t in test]
        Pt = np.load(f"{args.probs}_test.npy")
        Q = cap(test_l, Pt, args.iters, args.row_mass)
        a, b = top10(test_l, Pt), top10(test_l, Q)
        print(f"[test] top-10 sets changed for {np.mean([set(x) != set(y) for x, y in zip(a, b)]):.3f} "
              f"of queries, top-1 changed {np.mean([x[0] != y[0] for x, y in zip(a, b)]):.3f}")
        write_submission(args.submit, [t["query_id"] for t in test], b, k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
