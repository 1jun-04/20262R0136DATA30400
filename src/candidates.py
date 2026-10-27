"""Generate top-N candidate lists for every train and test instance.

Uses the per-review max-similarity dense retriever (dense_multi). The catalog
and test embeddings are reused from outputs/dense_multi_cache.npz; train
reviews are encoded here. Output CSVs feed the learning-to-rank stage.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from dense import MODEL_NAME, encode
from dense_multi import per_review_texts
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all


@torch.no_grad()
def max_sim_topk(q_emb: np.ndarray, doc_emb: torch.Tensor, k: int, block: int = 256) -> np.ndarray:
    """q_emb: (Q, 5, D) numpy, doc_emb: (N, D) on device. Returns (Q, k) doc indices."""
    out = []
    for i in tqdm(range(0, len(q_emb), block), desc="topk"):
        q = torch.from_numpy(q_emb[i:i + block]).to(doc_emb.device)   # (B, 5, D)
        sims = torch.einsum("brd,nd->brn", q, doc_emb).amax(dim=1)     # (B, N)
        out.append(sims.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def write_candidates(path: Path, qids: list[str], idx: np.ndarray, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    k = idx.shape[1]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)])
        for qid, row in zip(qids, idx):
            w.writerow([qid] + [ids[j] for j in row])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--cache", type=Path, default=Path("outputs/dense_multi_cache.npz"))
    parser.add_argument("--train-cache", type=Path, default=Path("outputs/train_multi_emb.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--val-size", type=int, default=2000)
    args = parser.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    catalog = load_catalog()
    train = load_train()
    test = load_test()
    ids = [c["item_id"] for c in catalog]

    cache = np.load(args.cache)
    doc_emb = torch.from_numpy(cache["doc_emb"]).to(device)
    test_emb = cache["test_emb"]

    if args.train_cache.exists():
        train_emb = np.load(args.train_cache)
    else:
        model = SentenceTransformer(MODEL_NAME, device=device)
        flat = [t for inst in train for t in per_review_texts(inst)]
        train_emb = encode(model, flat, 128).reshape(len(train), 5, -1)
        np.save(args.train_cache, train_emb)

    train_idx = max_sim_topk(train_emb, doc_emb, args.k)
    test_idx = max_sim_topk(test_emb, doc_emb, args.k)

    gold = [t["item_id"] for t in train]
    preds = [[ids[j] for j in row] for row in train_idx]
    val_preds, val_gold = preds[-args.val_size:], gold[-args.val_size:]
    for k in (10, 50, 100):
        if k <= args.k:
            print(f"[train] Recall@{k}={recall_at_k(preds, gold, k):.4f}   "
                  f"[val] Recall@{k}={recall_at_k(val_preds, val_gold, k):.4f}")

    write_candidates(args.out_dir / f"cand_train_top{args.k}.csv",
                     [t["query_id"] for t in train], train_idx, ids)
    write_candidates(args.out_dir / f"cand_test_top{args.k}.csv",
                     [t["query_id"] for t in test], test_idx, ids)
    print(f"[save] {args.out_dir}/cand_{{train,test}}_top{args.k}.csv")


if __name__ == "__main__":
    main()
