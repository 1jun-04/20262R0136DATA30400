"""Pseudo-labels for self-training.

The task allows training on the reviews of test_queries.json. For every
unlabeled query (the validation split, treated exactly like test, and the test
set) the current pipeline's top-1 product becomes a pseudo-label when the
cross-encoder is confident: softmax over its top-`k` scores gives p(top-1).
Validation gold labels are only used to report the precision of each
threshold, never as training labels.

Output (json): [{"query_id", "item_id", "split", "prob"}] above --min-prob.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fuse import rrf
from rerank import read_candidates
from utils.io import load_train, load_test


def top1_and_prob(cand_lists, scores, k, w):
    s = scores - scores.max(1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-scores, axis=1)
    ce_lists = [[cl[j] for j in row] for cl, row in zip(cand_lists, order)]
    fused = rrf([ce_lists, [cl[:k] for cl in cand_lists]], [1.0, w], top=1)
    top_ce = [l[0] for l in ce_lists]
    prob = p.max(1)
    # confident only when the fused top-1 equals the cross-encoder's top-1
    agree = np.array([f[0] == c for f, c in zip(fused, top_ce)])
    return [f[0] for f in fused], np.where(agree, prob, 0.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long")
    p.add_argument("--scores", default="outputs/ce_v10_long", help="prefix of *_val.npy / *_test.npy")
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--w", type=float, default=1.0, help="bi-encoder weight in the RRF fusion")
    p.add_argument("--min-prob", type=float, default=None,
                   help="threshold; default: lowest one with val precision >= --target")
    p.add_argument("--target", type=float, default=0.85)
    p.add_argument("--out", type=Path, default=Path("outputs/pseudo.json"))
    args = p.parse_args()

    train, test = load_train(), load_test()
    val = train[-args.val_size:]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
    val_lists = [cand_tr[t["query_id"]] for t in val]
    test_lists = [cand_te[t["query_id"]] for t in test]
    v_top, v_p = top1_and_prob(val_lists, np.load(f"{args.scores}_val.npy"), args.k, args.w)
    t_top, t_p = top1_and_prob(test_lists, np.load(f"{args.scores}_test.npy"), args.k, args.w)
    correct = np.array([a == t["item_id"] for a, t in zip(v_top, val)])
    print(f"[val] top-1 accuracy (all) = {correct.mean():.4f}")

    chosen = args.min_prob
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = v_p >= th
        prec = correct[m].mean() if m.any() else 0.0
        print(f"[val] p>={th:.1f}  coverage={m.mean():.3f}  precision={prec:.3f}  "
              f"| test coverage={(t_p >= th).mean():.3f}")
        if chosen is None and m.any() and prec >= args.target:
            chosen = th
    chosen = 0.9 if chosen is None else chosen
    print(f"[choose] min-prob={chosen}")

    rows = [{"query_id": t["query_id"], "item_id": a, "split": "val", "prob": float(q)}
            for t, a, q in zip(val, v_top, v_p) if q >= chosen]
    rows += [{"query_id": t["query_id"], "item_id": a, "split": "test", "prob": float(q)}
             for t, a, q in zip(test, t_top, t_p) if q >= chosen]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"[save] {args.out}  ({sum(r['split'] == 'val' for r in rows)} val, "
          f"{sum(r['split'] == 'test' for r in rows)} test)")


if __name__ == "__main__":
    main()
