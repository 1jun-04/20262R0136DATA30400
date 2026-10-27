"""Dense retrieval variant: encode each of the 5 reviews separately, then score
each product by the MAX similarity across the 5 per-review embeddings.

Intuition: different reviews highlight different product aspects. Treating
each review as its own query lets any single informative review carry the match,
rather than averaging the signal with chatty/off-topic reviews.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from bm25 import doc_from_item, write_submission
from dense import MODEL_NAME, encode
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all


def per_review_texts(instance: dict) -> list[str]:
    return [r["text"] for r in instance["reviews"]]


def search_max(query_emb_per_review: list[np.ndarray], doc_emb: np.ndarray,
               ids: list[str], k: int) -> list[list[str]]:
    """query_emb_per_review[i]: (5, D). Returns top-k item ids per query."""
    results = []
    for q5 in tqdm(query_emb_per_review, desc="search-max"):
        sims = q5 @ doc_emb.T          # (5, N)
        scores = sims.max(axis=0)      # (N,)
        top_idx = np.argpartition(-scores, kth=k)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        results.append([ids[i] for i in top_idx])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--submit", type=Path, default=Path("submissions/dense_multi.csv"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/dense_multi_cache.npz"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    catalog = load_catalog()
    train = load_train()
    test = load_test()
    catalog_ids = [c["item_id"] for c in catalog]

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    if args.cache.exists():
        print(f"[cache] loading {args.cache}")
        cache = np.load(args.cache)
        doc_emb = cache["doc_emb"]
        val_emb = cache["val_emb"]            # (val_size, 5, D)
        test_emb = cache["test_emb"]          # (len(test), 5, D)
    else:
        model = SentenceTransformer(MODEL_NAME, device=device)
        print("[encode] catalog ...")
        doc_emb = encode(model, [doc_from_item(c) for c in catalog], args.batch_size)

        val = train[-args.val_size:]
        print("[encode] val reviews (flat) ...")
        val_flat = [t for inst in val for t in per_review_texts(inst)]
        val_flat_emb = encode(model, val_flat, args.batch_size)
        val_emb = val_flat_emb.reshape(len(val), 5, -1)

        print("[encode] test reviews (flat) ...")
        test_flat = [t for inst in test for t in per_review_texts(inst)]
        test_flat_emb = encode(model, test_flat, args.batch_size)
        test_emb = test_flat_emb.reshape(len(test), 5, -1)

        np.savez_compressed(args.cache, doc_emb=doc_emb, val_emb=val_emb, test_emb=test_emb)
        print(f"[cache] saved {args.cache}")

    val = train[-args.val_size:]
    val_gold = [t["item_id"] for t in val]
    val_preds = search_max([val_emb[i] for i in range(len(val))], doc_emb, catalog_ids, args.k)
    print(f"[val max-pool] Recall@1={recall_at_k(val_preds, val_gold, 1):.4f}  "
          f"Recall@5={recall_at_k(val_preds, val_gold, 5):.4f}  "
          f"Recall@10={recall_at_k(val_preds, val_gold, args.k):.4f}")

    test_preds = search_max([test_emb[i] for i in range(len(test))], doc_emb, catalog_ids, args.k)
    test_qids = [t["query_id"] for t in test]
    write_submission(args.submit, test_qids, test_preds, k=args.k)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
