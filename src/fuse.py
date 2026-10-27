"""Score fusion on top of the fine-tuned bi-encoder.

Variants compared on the held-out split:
  concat      : 5 reviews concatenated into one query
  max         : each review encoded separately, max similarity over the 5
  concat+max  : s_concat + alpha * s_max
  +bm25 (RRF) : reciprocal-rank fusion of the best dense list with BM25
The best variant on validation is written as the test submission.
"""
import argparse
from pathlib import Path

import bm25s
import numpy as np
import torch
from transformers import AutoTokenizer

from bm25 import doc_from_item, query_from_instance, tokenize, write_submission
from rerank import BASE_MODEL, BiEncoder, encode_texts
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all


@torch.no_grad()
def dense_scores_topk(q_cat, q_rev, doc, alpha, k, block=512):
    """q_cat: (Q, D), q_rev: (Q, 5, D), doc: (N, D). Returns (Q, k) indices."""
    out = []
    for i in range(0, len(q_cat), block):
        s = q_cat[i:i + block] @ doc.T
        if alpha is not None:
            s_max = torch.einsum("brd,nd->brn", q_rev[i:i + block], doc).amax(1)
            s = s_max if alpha == "max" else s + alpha * s_max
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
    p.add_argument("--ckpt", type=Path, default=Path("outputs/finetuned.pt"))
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--depth", type=int, default=100)
    p.add_argument("--submit", type=Path, default=Path("submissions/finetuned_fused.csv"))
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    catalog, train, test = load_catalog(), load_train(), load_test()
    ids = [c["item_id"] for c in catalog]
    val = train[-args.val_size:]
    gold = [t["item_id"] for t in val]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    enc = lambda xs: encode_texts(model, tok, xs, device, args.max_len)
    doc = enc([doc_from_item(c) for c in catalog])

    def queries(insts):
        cat = enc([query_from_instance(t) for t in insts])
        rev = enc([r["text"] for t in insts for r in t["reviews"]]).view(len(insts), 5, -1)
        return cat, rev

    val_cat, val_rev = queries(val)
    test_cat, test_rev = queries(test)

    # BM25 lists
    bm = bm25s.BM25()
    bm.index([tokenize(doc_from_item(c)) for c in catalog], show_progress=False)
    bm_list = lambda insts: [[ids[j] for j in row] for row in bm.retrieve(
        [tokenize(query_from_instance(t)) for t in insts], k=args.depth, show_progress=False)[0]]
    val_bm = bm_list(val)

    to_ids = lambda idx: [[ids[j] for j in row] for row in idx]
    variants = {"concat": None, "max": "max", "concat+0.5max": 0.5, "concat+1.0max": 1.0}
    val_dense, results = {}, {}
    for name, a in variants.items():
        val_dense[name] = to_ids(dense_scores_topk(val_cat, val_rev, doc, a, args.depth))
        results[name] = recall_at_k(val_dense[name], gold, 10)
        print(f"[val] {name:<16} R@10={results[name]:.4f}  R@100={recall_at_k(val_dense[name], gold, 100):.4f}")

    best_dense = max(results, key=results.get)
    for w in (0.2, 0.35, 0.5):
        name = f"{best_dense}+bm25(w={w})"
        results[name] = recall_at_k(rrf([val_dense[best_dense], val_bm], [1.0, w]), gold, 10)
        print(f"[val] {name:<28} R@10={results[name]:.4f}")

    best = max(results, key=results.get)
    print(f"[best] {best}  R@10={results[best]:.4f}")

    dense_name = best.split("+bm25")[0]
    test_dense = to_ids(dense_scores_topk(test_cat, test_rev, doc, variants[dense_name], args.depth))
    if "+bm25" in best:
        w = float(best.split("w=")[1].rstrip(")"))
        preds = rrf([test_dense, bm_list(test)], [1.0, w])
    else:
        preds = test_dense
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
