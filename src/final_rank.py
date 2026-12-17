"""Final ranking: candidates -> (exclude) -> category agreement -> cross-encoder -> fusion.

  1. stage-2 candidate lists (fine-tuned bi-encoder, see fuse.py --cand-out)
  2. optionally drop products that are gold for a training query
  3. s2 = 1/(60+rank) + g * agree/60, agree = sum_c p(c|q) p(c|d)  (category.py)
  4. cross-encoder scores the top-K of the s2 order (cached to outputs/)
  5. final = 1/(60+rank_ce) + w_bi/(60+rank_s2) + g2 * agree/60
Fusion weights are grid-searched on the held-out split and reused for test.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bm25 import doc_from_item, query_from_instance, write_submission
from cross_rerank import CE_MODEL, score_pairs
from rerank import read_candidates
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all


def stage2(lists, agree, g):
    out, out_agree = [], []
    for l, a in zip(lists, agree):
        s = 1 / (60 + np.arange(len(l))) + g * a / 60
        order = np.argsort(-s, kind="stable")
        out.append([l[j] for j in order])
        out_agree.append(a[order])
    return out, out_agree


def fuse(lists, agree, ce, w_bi, g2, top=10):
    preds = []
    for l, a, s in zip(lists, agree, ce):
        k = min(len(s), len(l))
        s = s[:k]
        r_ce = np.empty(k)
        r_ce[np.argsort(-s)] = np.arange(k)
        score = 1 / (60 + r_ce) + w_bi / (60 + np.arange(k)) + g2 * a[:k] / 60
        preds.append([l[j] for j in np.argsort(-score)[:top]])
    return preds


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_ft")
    p.add_argument("--ce-ckpt", type=Path, default=Path("outputs/cross_v5.pt"))
    p.add_argument("--ce-base", default=CE_MODEL)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--k", type=int, default=40)
    p.add_argument("--g", type=float, default=0.3, help="category weight before the cross-encoder")
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--exclude-train-items", action="store_true")
    p.add_argument("--tag", default="final")
    p.add_argument("--submit", type=Path, default=Path("submissions/final_rank.csv"))
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    catalog, train, test = load_catalog(), load_train(), load_test()
    by_id = {c["item_id"]: c for c in catalog}
    row = {c["item_id"]: i for i, c in enumerate(catalog)}
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]

    c_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    c_te = read_candidates(Path(f"{args.cand}_test.csv"))
    val_l = [c_tr[t["query_id"]] for t in val]
    test_l = [c_te[t["query_id"]] for t in test]
    if args.exclude_train_items:
        ex_v = {t["item_id"] for t in train[:-args.val_size]}
        ex_t = {t["item_id"] for t in train}
        val_l = [[d for d in l if d not in ex_v] for l in val_l]
        test_l = [[d for d in l if d not in ex_t] for l in test_l]

    p_doc = np.load("outputs/cat_doc.npy").astype(np.float32)
    agree_of = lambda lists, pq: [p_doc[[row[d] for d in l]] @ q for l, q in zip(lists, pq)]
    val_a = agree_of(val_l, np.load("outputs/cat_query_val.npy").astype(np.float32))
    test_a = agree_of(test_l, np.load("outputs/cat_query_test.npy").astype(np.float32))

    print(f"[val] stage-2 R@10={recall_at_k(val_l, gold, 10):.4f}  R@{args.k}={recall_at_k(val_l, gold, args.k):.4f}")
    val_l, val_a = stage2(val_l, val_a, args.g)
    test_l, test_a = stage2(test_l, test_a, args.g)
    print(f"[val] +category  R@10={recall_at_k(val_l, gold, 10):.4f}  R@{args.k}={recall_at_k(val_l, gold, args.k):.4f}")

    tok = AutoTokenizer.from_pretrained(args.ce_base)
    model = AutoModelForSequenceClassification.from_pretrained(args.ce_base, num_labels=1).to(device)
    model.load_state_dict(torch.load(args.ce_ckpt, map_location=device))

    def ce_scores(insts, lists, split):
        path = Path(f"outputs/ce_{args.tag}_{split}_k{args.k}.npy")
        if path.exists():
            return np.load(path)
        pairs = [(query_from_instance(t), doc_from_item(by_id[d])) for t, l in zip(insts, lists) for d in l[:args.k]]
        flat = score_pairs(model, tok, pairs, device, args.max_len)
        s = np.full((len(insts), args.k), -1e4, dtype=np.float32)   # short lists are padded
        pos = 0
        for i, l in enumerate(lists):
            n = min(args.k, len(l))
            s[i, :n] = flat[pos:pos + n]
            pos += n
        np.save(path, s)
        return s

    val_ce = ce_scores(val, val_l, "val")
    best = (-1, None)
    for w_bi, g2 in itertools.product([0.0, 0.5, 0.75, 1.0, 1.5], [0.0, 0.1, 0.2, 0.3, 0.5]):
        r = recall_at_k(fuse(val_l, val_a, val_ce, w_bi, g2), gold, 10)
        if r > best[0]:
            best = (r, (w_bi, g2))
    print(f"[val] ce only R@10={recall_at_k(fuse(val_l, val_a, val_ce, 0.0, 0.0), gold, 10):.4f}")
    print(f"[best] w_bi={best[1][0]} g2={best[1][1]}  R@10={best[0]:.4f}")

    test_ce = ce_scores(test, test_l, "test")
    preds = fuse(test_l, test_a, test_ce, *best[1])
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
