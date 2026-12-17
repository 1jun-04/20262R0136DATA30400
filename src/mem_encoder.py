"""Review-group encoder: are two groups of reviews about the same product?

Used for the training-review evidence (memory_prior.py). Starts from the fine-tuned
product bi-encoder (ft_long.pt) and is trained contrastively on the training split
without the validation queries: the 5 reviews of an instance are split at random into
two groups (2-3 reviews each) that form a positive pair. Negatives are the other groups
in the batch plus, for every instance, a group of reviews of a hard negative product
(a training product among its top-50 candidates).
"""
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from rerank import BASE_MODEL, BiEncoder, read_candidates
from utils.io import load_train
from utils.seed import seed_all


def join(reviews):
    return " ".join(r["text"] for r in reviews)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="outputs/ft_long.pt")
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--ckpt", default="outputs/mem_encoder.pt")
    args = p.parse_args()
    seed_all(42)
    rng = random.Random(42)
    device = "cuda"

    train = load_train()[:-args.val_size]
    by_id = {t["item_id"]: t for t in train}
    cand = read_candidates(Path(f"{args.cand}_train.csv"))
    hard = {t["item_id"]: [d for d in cand[t["query_id"]][:50] if d in by_id and d != t["item_id"]]
            for t in train}

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).to(device)
    model.load_state_dict(torch.load(args.init, map_location=device))
    model.backbone.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train) // args.batch_size * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    enc = lambda xs: model(**tok(xs, padding=True, truncation=True, max_length=args.max_len,
                                 return_tensors="pt").to(device))

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        total = 0.0
        for s in range(len(train) // args.batch_size):
            batch = [train[i] for i in order[s * args.batch_size:(s + 1) * args.batch_size]]
            a_txt, b_txt, h_txt = [], [], []
            for t in batch:
                r = t["reviews"][:]
                rng.shuffle(r)
                cut = rng.choice([2, 3])
                a_txt.append(join(r[:cut]))
                b_txt.append(join(r[cut:]))
                h = by_id[rng.choice(hard[t["item_id"]])] if hard[t["item_id"]] else train[rng.randrange(len(train))]
                h_txt.append(join(rng.sample(h["reviews"], rng.choice([2, 3]))))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b, h = enc(a_txt), enc(b_txt), enc(h_txt)
            a, b, h = a.float(), b.float(), h.float()
            logits = a @ torch.cat([b, h]).T / args.tau
            target = torch.arange(len(batch), device=device)
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(b @ a.T / args.tau, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            if (s + 1) % 100 == 0:
                print(f"[epoch {epoch}] step {s + 1}  loss {total / (s + 1):.4f}", flush=True)
        print(f"[epoch {epoch}] loss {total / (len(train) // args.batch_size):.4f}", flush=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"[save] {args.ckpt}")


if __name__ == "__main__":
    main()
