"""Stage 3: cross-encoder reranking of the bi-encoder's top-K candidates.

Training: for every training query, the gold product plus `n_neg` hard
negatives drawn from the bi-encoder's candidate list (gold removed) form one
group; the loss is listwise softmax cross-entropy over the group.
Inference: the top-`rerank_k` candidates of each val/test query are scored by
the cross-encoder and fused with the bi-encoder ranking.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from bm25 import doc_from_item, query_from_instance, write_submission
from fuse import rrf
from rerank import read_candidates
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class GroupDataset(Dataset):
    def __init__(self, train, catalog_by_id, cand, n_neg, neg_depth, seed=42):
        self.train, self.catalog_by_id, self.cand = train, catalog_by_id, cand
        self.n_neg, self.neg_depth = n_neg, neg_depth
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.train)

    def __getitem__(self, idx):
        inst = self.train[idx]
        gold = inst["item_id"]
        pool = [c for c in self.cand[inst["query_id"]][:self.neg_depth] if c != gold]
        docs = [gold] + self.rng.sample(pool, self.n_neg)
        q = query_from_instance(inst)
        return [(q, doc_from_item(self.catalog_by_id[d])) for d in docs]


def make_collate(tok, max_len):
    def collate(batch):
        pairs = [p for group in batch for p in group]
        return tok([q for q, _ in pairs], [d for _, d in pairs], padding=True,
                   truncation="longest_first", max_length=max_len, return_tensors="pt")
    return collate


@torch.no_grad()
def score_pairs(model, tok, pairs, device, max_len, bs=128):
    model.eval()
    out = []
    for i in tqdm(range(0, len(pairs), bs), desc="ce-score", leave=False):
        chunk = pairs[i:i + bs]
        enc = tok([q for q, _ in chunk], [d for _, d in chunk], padding=True,
                  truncation="longest_first", max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(out).numpy()


def rerank_lists(model, tok, insts, cand_lists, catalog_by_id, device, max_len, k, save=None, chunk=1000):
    # build the (query, product) pairs chunk by chunk to keep RAM bounded
    parts = []
    for i in range(0, len(insts), chunk):
        pairs = [(query_from_instance(t), doc_from_item(catalog_by_id[d]))
                 for t, cl in zip(insts[i:i + chunk], cand_lists[i:i + chunk]) for d in cl[:k]]
        parts.append(score_pairs(model, tok, pairs, device, max_len))
    s = np.concatenate(parts).reshape(len(insts), k)
    if save is not None:   # scores aligned with cand_lists[:, :k]
        np.save(save, s.astype(np.float32))
    order = np.argsort(-s, axis=1)
    return [[cl[j] for j in row] for cl, row in zip(cand_lists, order)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_ft", help="prefix of *_train.csv / *_test.csv")
    p.add_argument("--base-model", default=CE_MODEL)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--n-neg", type=int, default=7)
    p.add_argument("--neg-depth", type=int, default=50)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8, help="groups per step")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--rerank-k", type=int, default=30)
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--exclude-train-items", action="store_true",
                   help="drop products that are gold for a training query from val/test candidates")
    p.add_argument("--skip-train", action="store_true", help="load --ckpt instead of training")
    p.add_argument("--val-only", action="store_true", help="stop after the validation report")
    p.add_argument("--pseudo", type=Path, default=None, help="pseudo-label json (pseudo.py)")
    p.add_argument("--vram-frac", type=float, default=0.6, help="max fraction of GPU memory for this process")
    p.add_argument("--w", type=float, default=None,
                   help="fixed bi-encoder weight in the final RRF (skip choosing it on val)")
    p.add_argument("--save-scores", default=None, help="prefix: save cross-encoder scores (*_val.npy, *_test.npy)")
    p.add_argument("--ckpt", type=Path, default=Path("outputs/cross.pt"))
    p.add_argument("--submit", type=Path, default=Path("submissions/cross.csv"))
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and args.vram_frac < 1.0:   # cap the caching allocator (shared 12 GB GPU)
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    catalog, train_all, test = load_catalog(), load_train(), load_test()
    catalog_by_id = {c["item_id"]: c for c in catalog}
    train, val = train_all[:-args.val_size], train_all[-args.val_size:]
    if args.full_train:
        train = train_all
    cand_train = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_test = read_candidates(Path(f"{args.cand}_test.csv"))
    val_cand = [cand_train[t["query_id"]] for t in val]
    test_cand = [cand_test[t["query_id"]] for t in test]
    if args.exclude_train_items:
        ex_val = {t["item_id"] for t in train_all[:-args.val_size]}
        ex_test = {t["item_id"] for t in train_all}
        val_cand = [[d for d in l if d not in ex_val] for l in val_cand]
        test_cand = [[d for d in l if d not in ex_test] for l in test_cand]
    gold = [t["item_id"] for t in val]
    if args.pseudo:
        # self-training: confident pseudo-labelled val/test queries join training
        by_qid = {t["query_id"]: t for t in val + test}
        pseudo = json.loads(args.pseudo.read_text(encoding="utf-8"))
        train = train + [{**by_qid[r["query_id"]], "item_id": r["item_id"]} for r in pseudo]
        cand_train = {**cand_train, **cand_test}
        print(f"[pseudo] +{len(pseudo)} pseudo-labelled queries -> {len(train)} training queries")

    tok =AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(device)

    loader = DataLoader(GroupDataset(train, catalog_by_id, cand_train, args.n_neg, args.neg_depth),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        collate_fn=make_collate(tok, args.max_len),
                        generator=torch.Generator().manual_seed(42))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    group = args.n_neg + 1

    def evaluate(save=None):
        ranked = rerank_lists(model, tok, val, val_cand, catalog_by_id, device, args.max_len, args.rerank_k, save)
        return recall_at_k(ranked, gold, 10), ranked

    print(f"[stage-2] val R@10={recall_at_k(val_cand, gold, 10):.4f}  "
          f"R@{args.rerank_k}={recall_at_k(val_cand, gold, args.rerank_k):.4f}")
    best, best_state = -1.0, None
    if args.skip_train:
        best_state = torch.load(args.ckpt, map_location=device)
        args.epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for enc in tqdm(loader, desc=f"epoch {epoch}"):
            enc = enc.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(**enc).logits.float().view(-1, group)
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()
        if args.full_train:
            print(f"[epoch {epoch}] loss={running / len(loader):.4f}")
            best_state = copy.deepcopy(model.state_dict())
            continue
        r10, _ = evaluate()
        print(f"[epoch {epoch}] loss={running / len(loader):.4f}  val R@10={r10:.4f}"
              + ("  *" if r10 > best else ""))
        if r10 > best:
            best, best_state = r10, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.ckpt)

    # fuse cross-encoder order with the bi-encoder order (val picks the weight)
    weights = [0.0, 0.5, 1.0, 2.0]
    w_best = 0.0 if args.w is None else args.w
    if not args.full_train and args.w is None:
        _, val_ce = evaluate(f"{args.save_scores}_val.npy" if args.save_scores else None)
        scores = {w: recall_at_k(rrf([val_ce, val_cand], [1.0, w], top=10), gold, 10) for w in weights}
        for w, s in scores.items():
            print(f"[val] ce + {w} * bi-encoder (RRF)  R@10={s:.4f}")
        w_best = max(scores, key=scores.get)
        print(f"[best] w={w_best}  R@10={scores[w_best]:.4f}")
        if args.val_only:
            return

    test_ce = rerank_lists(model, tok, test, test_cand, catalog_by_id, device, args.max_len, args.rerank_k,
                           f"{args.save_scores}_test.npy" if args.save_scores else None)
    preds = rrf([test_ce, test_cand], [1.0, w_best], top=10)
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
