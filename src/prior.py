"""Small score bonus for products that already appear in the training set.

About half of the test targets are training products, so instead of excluding
or forcing them we add a constant `beta` to their fused RRF score. For the
validation split the "seen" set is built from the other training instances only.
"""
import argparse
from pathlib import Path

import numpy as np

from bm25 import write_submission
from rerank import read_candidates
from utils.io import load_train, load_test
from utils.metrics import recall_at_k


def fused_scores(rankings, weights, k=60):
    out = []
    for rows in zip(*rankings):
        score = {}
        for w, row in zip(weights, rows):
            for r, d in enumerate(row):
                score[d] = score.get(d, 0.0) + w / (k + r + 1)
        out.append(score)
    return out


def apply_prior(scores, seen, beta, top=10):
    return [sorted(s, key=lambda d: s[d] + (beta if d in seen else 0.0), reverse=True)[:top]
            for s in scores]


def ranked(lists, scores):
    return [[l[j] for j in np.argsort(-s)] for l, s in zip(lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long")
    p.add_argument("--scores", nargs="+", default=["outputs/ce_review2_long_k100"])
    p.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.5],
                   help="one per score file, then the bi-encoder weight")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--submit", type=Path, default=None)
    p.add_argument("--beta", type=float, default=None,
                   help="fixed bonus in units of 1/61; val cannot pick it (no val target repeats in train)")
    args = p.parse_args()

    train, test = load_train(), load_test()
    val, rest = train[-args.val_size:], train[:-args.val_size]
    gold = [t["item_id"] for t in val]
    seen_val = {t["item_id"] for t in rest}
    seen_test = {t["item_id"] for t in train}
    print(f"[seen] val gold in seen set: {np.mean([g in seen_val for g in gold]):.3f}")

    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
    val_l = [cand_tr[t["query_id"]][:args.k] for t in val]
    test_l = [cand_te[t["query_id"]][:args.k] for t in test]

    val_s = fused_scores([*[ranked(val_l, np.load(f"{s}_val.npy")) for s in args.scores], val_l],
                         args.weights)
    unit = 1.0 / 61  # RRF score of rank 1 with weight 1
    best = (-1.0, 0.0)
    for frac in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        r = recall_at_k(apply_prior(val_s, seen_val, frac * unit), gold, 10)
        print(f"[val] beta={frac:.2f}/61  R@10={r:.4f}")
        if r > best[0]:
            best = (r, frac)
    print(f"[best] beta={best[1]:.2f}/61  R@10={best[0]:.4f}")

    if args.submit:
        test_s = fused_scores([*[ranked(test_l, np.load(f"{s}_test.npy")) for s in args.scores],
                               test_l], args.weights)
        beta = best[1] if args.beta is None else args.beta
        preds = apply_prior(test_s, seen_test, beta * unit)
        print(f"[test] beta={beta:.2f}/61, top-1 seen: "
              f"{np.mean([p_[0] in seen_test for p_ in preds]):.3f}")
        write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
        print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
