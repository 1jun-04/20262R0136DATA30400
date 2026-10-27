"""BM25 baseline: lexical retrieval over product metadata (bm25s backend)."""
import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

import bm25s
import numpy as np
from tqdm import tqdm

from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def doc_from_item(item: dict) -> str:
    parts = [item.get(f, "") or "" for f in ("title", "store", "features", "description")]
    return " ".join(parts)


def query_from_instance(instance: dict) -> str:
    return " ".join(r["text"] for r in instance["reviews"])


def write_submission(
    path: Path,
    query_ids: Iterable[str],
    preds: Iterable[list[str]],
    k: int = 10,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qid, pred in zip(query_ids, preds):
            row = {"query_id": qid}
            row.update({f"item_id_{r}": pid for r, pid in enumerate(pred[:k], start=1)})
            writer.writerow(row)


def topk_from_scores(scores: np.ndarray, catalog_ids: list[str], k: int) -> list[str]:
    top_idx = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return [catalog_ids[i] for i in top_idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--submit", type=Path, default=Path("submissions/bm25.csv"))
    args = parser.parse_args()

    seed_all(42)

    print("[load] catalog, train, test ...")
    catalog = load_catalog()
    train = load_train()
    test = load_test()
    catalog_ids = [c["item_id"] for c in catalog]

    print(f"[tokenize] {len(catalog):,} catalog documents ...")
    doc_tokens = [tokenize(doc_from_item(c)) for c in tqdm(catalog)]

    print("[index] bm25s ...")
    retriever = bm25s.BM25()
    retriever.index(doc_tokens)

    # --- validation ---
    val = train[-args.val_size:]
    print(f"[tokenize] {len(val):,} val queries ...")
    val_qtokens = [tokenize(query_from_instance(t)) for t in val]
    print("[search] val ...")
    val_doc_ids, _ = retriever.retrieve(val_qtokens, k=args.k, show_progress=True)
    val_preds = [[catalog_ids[i] for i in row] for row in val_doc_ids]
    val_gold = [t["item_id"] for t in val]
    print(f"[val] Recall@1={recall_at_k(val_preds, val_gold, 1):.4f}  "
          f"Recall@5={recall_at_k(val_preds, val_gold, 5):.4f}  "
          f"Recall@10={recall_at_k(val_preds, val_gold, args.k):.4f}")

    # --- test ---
    print(f"[tokenize] {len(test):,} test queries ...")
    test_qtokens = [tokenize(query_from_instance(t)) for t in test]
    print("[search] test ...")
    test_doc_ids, _ = retriever.retrieve(test_qtokens, k=args.k, show_progress=True)
    test_preds = [[catalog_ids[i] for i in row] for row in test_doc_ids]
    test_qids = [t["query_id"] for t in test]
    write_submission(args.submit, test_qids, test_preds, k=args.k)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
