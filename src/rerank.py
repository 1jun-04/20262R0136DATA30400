"""Cross-encoder reranker fine-tuned with pairwise contrastive loss.

Stage 1 (dense/BM25) retrieves top-N candidates per query. This script trains a
cross-encoder on (query, candidate_doc) pairs with the gold product as positive
and hard negatives mined from the top-N (excluding gold). Loss: InfoNCE.

Base model: `cross-encoder/ms-marco-MiniLM-L-6-v2` — MSMARCO-trained, not
fine-tuned on Amazon review data.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from bm25 import doc_from_item, query_from_instance, write_submission
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # bi-encoder for scoring
MAX_LEN_Q = 256
MAX_LEN_D = 256


class RankingPairDataset(Dataset):
    """One training example = (query_text, positive_doc, [negatives])."""

    def __init__(self, train: list[dict], catalog: list[dict], candidates: dict[str, list[str]],
                 n_neg: int = 7):
        self.train = train
        self.catalog_by_id = {c["item_id"]: c for c in catalog}
        self.candidates = candidates
        self.n_neg = n_neg

    def __len__(self):
        return len(self.train)

    def __getitem__(self, idx):
        inst = self.train[idx]
        q = query_from_instance(inst)
        pos_id = inst["item_id"]
        pos_doc = doc_from_item(self.catalog_by_id[pos_id])

        # mine hard negatives: top candidates minus the positive
        pool = [cid for cid in self.candidates[inst["query_id"]] if cid != pos_id]
        if len(pool) < self.n_neg:
            # fall back to random catalog ids
            pool = pool + list(np.random.choice(
                list(self.catalog_by_id.keys()), self.n_neg - len(pool), replace=False
            ))
        neg_ids = pool[:self.n_neg]
        neg_docs = [doc_from_item(self.catalog_by_id[nid]) for nid in neg_ids]
        return {"query": q, "pos_doc": pos_doc, "neg_docs": neg_docs}


def mean_pool(output, attention_mask):
    tok = output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).float()
    return (tok * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class BiEncoder(torch.nn.Module):
    def __init__(self, name=BASE_MODEL):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)

    def encode(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        emb = mean_pool(out, attention_mask)
        return F.normalize(emb, dim=-1)


def collate(batch, tokenizer):
    queries = [b["query"] for b in batch]
    pos_docs = [b["pos_doc"] for b in batch]
    neg_docs = [doc for b in batch for doc in b["neg_docs"]]
    n_neg = len(batch[0]["neg_docs"])

    q_enc = tokenizer(queries, padding=True, truncation=True, max_length=MAX_LEN_Q, return_tensors="pt")
    p_enc = tokenizer(pos_docs, padding=True, truncation=True, max_length=MAX_LEN_D, return_tensors="pt")
    n_enc = tokenizer(neg_docs, padding=True, truncation=True, max_length=MAX_LEN_D, return_tensors="pt")
    return q_enc, p_enc, n_enc, n_neg


def info_nce(q_emb, pos_emb, neg_emb, n_neg, temperature=0.05):
    B = q_emb.size(0)
    neg_emb = neg_emb.view(B, n_neg, -1)  # (B, n_neg, D)
    pos_logit = (q_emb.unsqueeze(1) * pos_emb.unsqueeze(1)).sum(-1)  # (B, 1)
    neg_logit = (q_emb.unsqueeze(1) * neg_emb).sum(-1)               # (B, n_neg)
    logits = torch.cat([pos_logit, neg_logit], dim=1) / temperature
    labels = torch.zeros(B, dtype=torch.long, device=q_emb.device)
    return F.cross_entropy(logits, labels)


def read_candidates(csv_path: Path, k: int) -> dict[str, list[str]]:
    import csv as _csv
    cand = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            cand[row["query_id"]] = [row[f"item_id_{i}"] for i in range(1, k + 1)]
    return cand


def rerank_with_bi(model: BiEncoder, tokenizer, queries: list[str], docs_per_query: list[list[str]],
                   device: str, k: int = 10) -> list[list[int]]:
    """Return reordered indices (into docs_per_query[i]) ranked by trained bi-encoder."""
    model.eval()
    ranked = []
    with torch.no_grad():
        for q, docs in tqdm(list(zip(queries, docs_per_query)), desc="rerank"):
            q_enc = tokenizer([q], padding=True, truncation=True, max_length=MAX_LEN_Q, return_tensors="pt").to(device)
            d_enc = tokenizer(docs, padding=True, truncation=True, max_length=MAX_LEN_D, return_tensors="pt").to(device)
            q_emb = model.encode(q_enc["input_ids"], q_enc["attention_mask"])
            d_emb = model.encode(d_enc["input_ids"], d_enc["attention_mask"])
            scores = (q_emb @ d_emb.T).squeeze(0).cpu().numpy()
            order = np.argsort(-scores)
            ranked.append(order[:k].tolist())
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-train", type=Path, required=True,
                        help="train-side candidates CSV: query_id -> top-K item_ids")
    parser.add_argument("--candidates-test", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=100,
                        help="number of candidates per query available in the files")
    parser.add_argument("--n-neg", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--submit", type=Path, default=Path("submissions/rerank.csv"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/rerank.pt"))
    args = parser.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    catalog = load_catalog()
    train = load_train()
    test = load_test()

    print("[load candidates]")
    cand_train = read_candidates(args.candidates_train, args.candidate_k)
    cand_test = read_candidates(args.candidates_test, args.candidate_k)
    # keep only train instances for which we have candidates
    train = [t for t in train if t["query_id"] in cand_train]

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).to(device)

    ds = RankingPairDataset(train, catalog, cand_train, n_neg=args.n_neg)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, tokenizer))

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n_batches = 0.0, 0
        for q_enc, p_enc, n_enc, n_neg in tqdm(loader, desc=f"epoch {epoch}"):
            q_enc = {k: v.to(device) for k, v in q_enc.items()}
            p_enc = {k: v.to(device) for k, v in p_enc.items()}
            n_enc = {k: v.to(device) for k, v in n_enc.items()}
            q_emb = model.encode(q_enc["input_ids"], q_enc["attention_mask"])
            p_emb = model.encode(p_enc["input_ids"], p_enc["attention_mask"])
            ne_emb = model.encode(n_enc["input_ids"], n_enc["attention_mask"])
            loss = info_nce(q_emb, p_emb, ne_emb, n_neg)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.item()
            n_batches += 1
        print(f"[epoch {epoch}] loss={total / n_batches:.4f}")

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"[save] {args.ckpt}")

    # --- rerank test ---
    catalog_by_id = {c["item_id"]: c for c in catalog}
    test_qids = [t["query_id"] for t in test]
    test_queries = [query_from_instance(t) for t in test]
    test_docs = [[doc_from_item(catalog_by_id[cid]) for cid in cand_test[qid]]
                 for qid, t in zip(test_qids, test)]

    orders = rerank_with_bi(model, tokenizer, test_queries, test_docs, device, k=10)
    preds = [[cand_test[qid][i] for i in order]
             for qid, order in zip(test_qids, orders)]
    write_submission(args.submit, test_qids, preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
