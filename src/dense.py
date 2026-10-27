"""Dense retrieval baseline: sentence-transformers embeddings + cosine similarity.

Model: `sentence-transformers/all-MiniLM-L6-v2` — general-purpose, 384-dim,
not fine-tuned on Amazon review data (verified via model card).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from bm25 import doc_from_item, query_from_instance, topk_from_scores, write_submission
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def encode(model: SentenceTransformer, texts: list[str], batch_size: int = 128) -> np.ndarray:
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine == dot product
    )
    return emb.astype(np.float32)


def cosine_topk(query_emb: np.ndarray, doc_emb: np.ndarray, ids: list[str], k: int) -> list[list[str]]:
    """query_emb: (Q, D), doc_emb: (N, D) — both L2-normalized."""
    # chunk queries to control memory
    results = []
    Q_BLOCK = 512
    for i in tqdm(range(0, len(query_emb), Q_BLOCK), desc="search"):
        block = query_emb[i:i + Q_BLOCK]
        sims = block @ doc_emb.T  # (Qb, N)
        for row in sims:
            results.append(topk_from_scores(row, ids, k))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--submit", type=Path, default=Path("submissions/dense.csv"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/dense_cache.npz"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    print("[load] data ...")
    catalog = load_catalog()
    train = load_train()
    test = load_test()
    catalog_ids = [c["item_id"] for c in catalog]

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    if args.cache.exists():
        print(f"[cache] loading {args.cache}")
        cache = np.load(args.cache)
        doc_emb = cache["doc_emb"]
        val_emb = cache["val_emb"]
        test_emb = cache["test_emb"]
    else:
        print(f"[model] {MODEL_NAME}")
        model = SentenceTransformer(MODEL_NAME, device=device)

        print("[encode] catalog ...")
        doc_texts = [doc_from_item(c) for c in catalog]
        doc_emb = encode(model, doc_texts, args.batch_size)

        val = train[-args.val_size:]
        print("[encode] validation queries ...")
        val_texts = [query_from_instance(t) for t in val]
        val_emb = encode(model, val_texts, args.batch_size)

        print("[encode] test queries ...")
        test_texts = [query_from_instance(t) for t in test]
        test_emb = encode(model, test_texts, args.batch_size)

        np.savez_compressed(
            args.cache, doc_emb=doc_emb, val_emb=val_emb, test_emb=test_emb,
        )
        print(f"[cache] saved {args.cache}")

    val = train[-args.val_size:]
    print(f"[eval] Recall@{args.k} on {len(val):,} held-out ...")
    val_preds = cosine_topk(val_emb, doc_emb, catalog_ids, args.k)
    val_gold = [t["item_id"] for t in val]
    print(f"[val] Recall@1={recall_at_k(val_preds, val_gold, 1):.4f}  "
          f"Recall@5={recall_at_k(val_preds, val_gold, 5):.4f}  "
          f"Recall@10={recall_at_k(val_preds, val_gold, args.k):.4f}")

    print(f"[test] top-{args.k} for {len(test):,} ...")
    test_preds = cosine_topk(test_emb, doc_emb, catalog_ids, args.k)
    test_qids = [t["query_id"] for t in test]
    write_submission(args.submit, test_qids, test_preds, k=args.k)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
