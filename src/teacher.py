"""Cross-fitted cross-encoder scores for distilling into the bi-encoder.

The training queries (validation split excluded) are split into `folds` parts.
For each part, a cross-encoder is trained on the other parts and then scores
the part's [gold + top-`depth` non-gold candidates]. A cross-encoder never
scores queries it was trained on, so its scores on the gold product are not
inflated by memorisation.

Output (npz): qids (N,), ids (N, depth+1) with the gold first, scores (N, depth+1).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from bm25 import doc_from_item, query_from_instance
from cross_rerank import GroupDataset, make_collate, score_pairs
from rerank import read_candidates
from utils.io import load_catalog, load_train
from utils.seed import seed_all

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"


def train_ce(insts, catalog_by_id, cand, args, device):
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(device)
    loader = DataLoader(GroupDataset(insts, catalog_by_id, cand, args.n_neg, args.neg_depth),
                        batch_size=args.batch_size, shuffle=True, drop_last=True,
                        collate_fn=make_collate(tok, args.max_len),
                        generator=torch.Generator().manual_seed(42))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    group = args.n_neg + 1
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
        print(f"  [epoch {epoch}] loss={running / len(loader):.4f}", flush=True)
    return model, tok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", type=Path, default=Path("outputs/cand_ft_train.csv"))
    p.add_argument("--base-model", default=CE_MODEL)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--depth", type=int, default=50)
    p.add_argument("--n-neg", type=int, default=7)
    p.add_argument("--neg-depth", type=int, default=50)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--out", type=Path, default=Path("outputs/teacher_train.npz"))
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    catalog, train_all = load_catalog(), load_train()
    catalog_by_id = {c["item_id"]: c for c in catalog}
    train = train_all[:-args.val_size]
    cand = read_candidates(args.cand)

    order = np.random.default_rng(42).permutation(len(train))
    parts = np.array_split(order, args.folds)
    qids, ids, scores = [], [], []
    for f, part in enumerate(parts):
        print(f"[fold {f + 1}/{args.folds}] train on {len(train) - len(part)}, score {len(part)}", flush=True)
        held = set(part.tolist())
        rest = [train[i] for i in order if i not in held]
        model, tok = train_ce(rest, catalog_by_id, cand, args, device)
        insts = [train[i] for i in part]
        lists = []
        for t in insts:
            negs = [c for c in cand[t["query_id"]] if c != t["item_id"]][:args.depth]
            lists.append([t["item_id"]] + negs)
        pairs = [(query_from_instance(t), doc_from_item(catalog_by_id[d]))
                 for t, l in zip(insts, lists) for d in l]
        s = score_pairs(model, tok, pairs, device, args.max_len).reshape(len(insts), args.depth + 1)
        top1 = (s.argmax(1) == 0).mean()
        print(f"  [fold {f + 1}] gold ranked first among {args.depth + 1}: {top1:.4f}", flush=True)
        qids += [t["query_id"] for t in insts]
        ids += lists
        scores.append(s)
        del model
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, qids=np.array(qids), ids=np.array(ids), scores=np.concatenate(scores).astype(np.float32))
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
