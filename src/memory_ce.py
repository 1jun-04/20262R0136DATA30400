"""Review-pair cross-encoder for the training-review evidence (memory_prior.py).

Reads one query review and one training review of a candidate product and scores
whether both are about the same product. A candidate's score is aggregated over all
(query review, training review) pairs, so the same model applies to the 3+2 proxy on
validation and to the 5+5 setting on test.

Training uses the training split without the validation queries: the 5 reviews of an
instance are split into 3 query reviews and 2 "training reviews" of the gold product;
negatives are n_neg other training products from the instance's top-50 candidates,
each represented by 2 random reviews. The loss is listwise over [gold + negatives] on
the mean pair logit.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from rerank import read_candidates
from review_ce import CE_MODEL, score_pairs_fast
from utils.io import load_train
from utils.seed import seed_all


def load_scorer(ckpt, max_len=256, bs=256):
    tok = AutoTokenizer.from_pretrained(CE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(CE_MODEL, num_labels=1, dtype=torch.float32).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    return lambda pairs: score_pairs_fast(model, tok, pairs, "cuda", max_len, bs)


def ce_feats(queries, lists, mask, mem_of, scorer, chunk=1000):
    """mask (n, k): entries to score; mem_of(i, d) -> training reviews of candidate d for query i.
    Returns (n, k, 3): mean, max and mean-over-query-reviews-of-max of the pair logits."""
    n, k = mask.shape
    G = np.zeros((n, k, 3), np.float32)
    for x in tqdm(range(0, n, chunk), desc="memory-ce"):
        pairs, spans = [], []
        for i in range(x, min(x + chunk, n)):
            q = [r["text"] for r in queries[i]]
            for j in np.flatnonzero(mask[i]):
                m = [r["text"] for r in mem_of(i, lists[i][j])]
                spans.append((i, j, len(q), len(m), len(pairs)))
                pairs += [(a, b) for a in q for b in m]
        if not pairs:
            continue
        s = scorer(pairs)
        for i, j, nq, nm, st in spans:
            v = s[st:st + nq * nm].reshape(nq, nm)
            G[i, j] = (v.mean(), v.max(), v.max(1).mean())
    return G


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8, help="instances per batch")
    p.add_argument("--n-neg", type=int, default=7)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--vram-frac", type=float, default=0.7)
    p.add_argument("--ckpt", default="outputs/memory_ce.pt")
    args = p.parse_args()
    seed_all(42)
    rng = random.Random(42)
    torch.cuda.set_per_process_memory_fraction(args.vram_frac)

    train = load_train()[:-args.val_size]
    by_id = {t["item_id"]: t for t in train}
    cand = read_candidates(Path(f"{args.cand}_train.csv"))
    hard = {t["item_id"]: [d for d in cand[t["query_id"]][:50] if d in by_id and d != t["item_id"]]
            for t in train}
    print(f"[data] {len(train)} instances, mean hard negatives {np.mean([len(v) for v in hard.values()]):.1f}")

    tok = AutoTokenizer.from_pretrained(CE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(CE_MODEL, num_labels=1, dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_batches = len(train) // args.batch_size
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * n_batches * args.epochs), n_batches * args.epochs)
    scaler = torch.amp.GradScaler()
    group = args.n_neg + 1

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        total = 0.0
        bar = tqdm(range(n_batches), desc=f"epoch {epoch}")
        for s in bar:
            pairs = []
            for t in (train[i] for i in order[s * args.batch_size:(s + 1) * args.batch_size]):
                r = t["reviews"][:]
                rng.shuffle(r)
                q, own = r[:3], r[3:5]
                pool = hard[t["item_id"]]
                negs = rng.sample(pool, min(args.n_neg, len(pool)))
                while len(negs) < args.n_neg:
                    d = train[rng.randrange(len(train))]["item_id"]
                    if d != t["item_id"] and d not in negs:
                        negs.append(d)
                mems = [own] + [rng.sample(by_id[d]["reviews"], 2) for d in negs]
                pairs += [(a["text"], b["text"]) for m in mems for a in q for b in m]
            enc = tok([a for a, _ in pairs], [b for _, b in pairs], padding=True, truncation="longest_first",
                      max_length=args.max_len, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.float().view(-1, group, 6).mean(-1)
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device="cuda"))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if (s + 1) % 200 == 0:
                bar.set_postfix(loss=f"{total / (s + 1):.4f}")
        print(f"[epoch {epoch}] loss {total / n_batches:.4f}", flush=True)
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"[save] {args.ckpt}")


if __name__ == "__main__":
    main()
