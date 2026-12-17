"""Score fusion on top of fine-tuned bi-encoders.

Variants compared on the held-out split:
  concat      : 5 reviews concatenated into one query
  max         : each review encoded separately, max similarity over the 5
  concat+max  : s_concat + alpha * s_max
  +bm25 (RRF) : reciprocal-rank fusion of the best dense list with BM25
Several checkpoints can be given (`--ckpt a.pt b.pt`, matching `--base-model`);
their dense scores are summed. The best variant on validation is written as the
test submission. With `--cand-out`, top-`depth` candidate lists from the best
dense variant are also written for train / test (input to the next stage).
"""
import argparse
from pathlib import Path

import bm25s
import numpy as np
import torch
from transformers import AutoTokenizer

from bm25 import doc_from_item, query_from_instance, tokenize, write_submission
from candidates import write_candidates
from rerank import BASE_MODEL, BiEncoder, encode_texts
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

ALPHAS = {"concat": None, "max": "max", "concat+0.5max": 0.5, "concat+1.0max": 1.0}


class Encoded:
    """Catalog + query embeddings of one fine-tuned model."""

    def __init__(self, ckpt, base, catalog, insts, device, max_len):
        tok = AutoTokenizer.from_pretrained(base)
        model = BiEncoder(base).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        enc = lambda xs: encode_texts(model, tok, xs, device, max_len).half()
        self.doc = enc([doc_from_item(c) for c in catalog])
        self.cat = enc([query_from_instance(t) for t in insts])
        self.rev = enc([r["text"] for t in insts for r in t["reviews"]]).view(len(insts), 5, -1)
        del model
        torch.cuda.empty_cache()


@torch.no_grad()
def dense_topk(models, rows, alpha, k, block=256):
    """Sum of per-model scores for query rows `rows`. Returns (len(rows), k) indices."""
    out = []
    for i in range(0, len(rows), block):
        r = rows[i:i + block]
        s = 0
        for m in models:
            sm = (m.cat[r] @ m.doc.T).float()
            if alpha is not None:
                smax = torch.einsum("brd,nd->brn", m.rev[r], m.doc).amax(1).float()
                sm = smax if alpha == "max" else sm + alpha * smax
            s = s + sm
        out.append(s.topk(k, dim=1).indices.cpu())
    return torch.cat(out).numpy()


def rrf(lists, weights, k=60, top=10):
    fused = []
    for rows in zip(*lists):
        score = {}
        for w, row in zip(weights, rows):
            for r, d in enumerate(row):
                score[d] = score.get(d, 0.0) + w / (k + r + 1)
        fused.append(sorted(score, key=score.get, reverse=True)[:top])
    return fused


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, nargs="+", default=[Path("outputs/finetuned.pt")])
    p.add_argument("--base-model", nargs="+", default=[BASE_MODEL])
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--submit", type=Path, default=Path("submissions/finetuned_fused.csv"))
    p.add_argument("--cand-out", type=Path, default=None, help="prefix for candidate CSVs")
    p.add_argument("--exclude-train-items", action="store_true",
                   help="drop products that are gold for a training query (each product is the "
                        "target of at most one query, so they cannot be the answer elsewhere)")
    p.add_argument("--variant", choices=list(ALPHAS), default=None,
                   help="fix the dense variant (when val is part of training and cannot choose)")
    args = p.parse_args()
    bases = args.base_model * len(args.ckpt) if len(args.base_model) == 1 else args.base_model

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    catalog, train, test = load_catalog(), load_train(), load_test()
    ids = [c["item_id"] for c in catalog]
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]

    # rows: [train (incl. val at the end) | test] if candidates are needed, else [val | test]
    insts = (train if args.cand_out else val) + test
    n_q = len(insts) - len(test)
    val_rows = torch.arange(n_q - len(val), n_q)
    test_rows = torch.arange(n_q, len(insts))
    models = [Encoded(c, b, catalog, insts, device, args.max_len) for c, b in zip(args.ckpt, bases)]

    bm = bm25s.BM25()
    bm.index([tokenize(doc_from_item(c)) for c in catalog], show_progress=False)
    bm_list = lambda xs: [[ids[j] for j in row] for row in bm.retrieve(
        [tokenize(query_from_instance(t)) for t in xs], k=args.depth, show_progress=False)[0]]
    # val queries may not point at the other training products; test queries at none of them
    excl_val = {t["item_id"] for t in train[:-args.val_size]} if args.exclude_train_items else set()
    excl_test = {t["item_id"] for t in train} if args.exclude_train_items else set()
    drop = lambda lists, ex: [[d for d in l if d not in ex] for l in lists]

    val_bm = drop(bm_list(val), excl_val)

    to_ids = lambda idx: [[ids[j] for j in row] for row in idx]
    val_dense, results = {}, {}
    for name, a in ALPHAS.items():
        val_dense[name] = drop(to_ids(dense_topk(models, val_rows, a, args.depth)), excl_val)
        results[name] = recall_at_k(val_dense[name], gold, 10)
        print(f"[val] {name:<16} R@10={results[name]:.4f}  R@50={recall_at_k(val_dense[name], gold, 50):.4f}"
              f"  R@100={recall_at_k(val_dense[name], gold, 100):.4f}")

    best_dense = args.variant or max(results, key=results.get)
    for w in (0.1, 0.2, 0.35):
        name = f"{best_dense}+bm25(w={w})"
        results[name] = recall_at_k(rrf([val_dense[best_dense], val_bm], [1.0, w]), gold, 10)
        print(f"[val] {name:<28} R@10={results[name]:.4f}")

    best = max(results, key=results.get)
    print(f"[best] {best}  R@10={results[best]:.4f}")

    test_idx = dense_topk(models, test_rows, ALPHAS[best_dense], args.depth)
    test_dense = drop(to_ids(test_idx), excl_test)
    if "+bm25" in best:
        w = float(best.split("w=")[1].rstrip(")"))
        preds = rrf([test_dense, drop(bm_list(test), excl_test)], [1.0, w])
    else:
        preds = test_dense
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")

    if args.cand_out:
        train_idx = dense_topk(models, torch.arange(n_q), ALPHAS[best_dense], args.depth)
        write_candidates(Path(f"{args.cand_out}_train.csv"), [t["query_id"] for t in train], train_idx, ids)
        write_candidates(Path(f"{args.cand_out}_test.csv"), [t["query_id"] for t in test], test_idx, ids)
        print(f"[save] {args.cand_out}_{{train,test}}.csv")


if __name__ == "__main__":
    main()
