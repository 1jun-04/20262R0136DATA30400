"""Review memory: match new reviews against the stored reviews of training products.

About half of the test targets are products that already appear in the
training set, where five reviews of them are known. For those products a
review-to-review similarity is added to the review-to-description score.

Validation mimics this: a fraction `seen_frac` of held-out queries keep 3 reviews
as the query and lend the other 2 to their product's memory; the rest keep
all 5 reviews and their product has no memory. Products of the first 18k
training queries always have memory (their 5 reviews).

score(q, d) = s_bi(q, d) + lam * max(0, s_mem(q, d) - mu)   (s_mem only for products with memory)
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from bm25 import doc_from_item
from rerank import BASE_MODEL, BiEncoder, encode_texts
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all


def l2n(x):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-9)


@torch.no_grad()
def bi_scores(model, tok, doc, queries, device, max_len, alpha=0.5):
    """queries: list of review lists. concat score + alpha * per-review max."""
    cat = encode_texts(model, tok, [" ".join(r) for r in queries], device, max_len)
    flat = [x for r in queries for x in r]
    rev = encode_texts(model, tok, flat, device, max_len)
    s = cat @ doc.T
    pos = 0
    smax = torch.empty_like(s)
    for i, r in enumerate(queries):
        smax[i] = (rev[pos:pos + len(r)] @ doc.T).amax(0)
        pos += len(r)
    return s + alpha * smax


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("outputs/ft_v2.pt"))
    p.add_argument("--mem-encoder", choices=["base", "ft"], default="base",
                   help="encoder for review-to-review similarity")
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--seen-frac", type=float, default=0.53)
    p.add_argument("--max-len", type=int, default=256)
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    catalog, train = load_catalog(), load_train()
    row = {c["item_id"]: i for i, c in enumerate(catalog)}
    fit, val = train[:-args.val_size], train[-args.val_size:]

    rng = np.random.default_rng(42)
    seen = np.zeros(len(val), bool)
    seen[rng.choice(len(val), int(round(args.seen_frac * len(val))), replace=False)] = True
    texts = lambda t: [r["text"] for r in t["reviews"]]
    queries = [texts(t)[:3] if s else texts(t) for t, s in zip(val, seen)]
    memory = {t["item_id"]: texts(t) for t in fit}
    memory.update({t["item_id"]: texts(t)[3:] for t, s in zip(val, seen) if s})
    gold = [t["item_id"] for t in val]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    doc = encode_texts(model, tok, [doc_from_item(c) for c in catalog], device, args.max_len)
    s_bi = bi_scores(model, tok, doc, queries, device, args.max_len)

    mem_model = model if args.mem_encoder == "ft" else BiEncoder(BASE_MODEL).to(device)
    mem_ids = list(memory)
    mem_flat = [x for d in mem_ids for x in memory[d]]
    mem_emb = encode_texts(mem_model, tok, mem_flat, device, args.max_len)
    cent, pos = [], 0
    for d in mem_ids:
        n = len(memory[d])
        cent.append(mem_emb[pos:pos + n].mean(0))
        pos += n
    mem_cent = l2n(torch.stack(cent))
    q_flat = [x for r in queries for x in r]
    q_emb = encode_texts(mem_model, tok, q_flat, device, args.max_len)
    q_cent, pos = [], 0
    for r in queries:
        q_cent.append(q_emb[pos:pos + len(r)].mean(0))
        pos += len(r)
    q_cent = l2n(torch.stack(q_cent))
    s_mem_small = q_cent @ mem_cent.T                              # (Q, |mem|)
    mem_cols = torch.tensor([row[d] for d in mem_ids], device=device)

    ids = [c["item_id"] for c in catalog]

    def evaluate(lam, mu):
        s = s_bi.clone()
        s[:, mem_cols] += lam * (s_mem_small - mu).clamp(min=0)
        top = s.topk(100, dim=1).indices.cpu().numpy()
        preds = [[ids[j] for j in r] for r in top]
        out = {}
        for name, mask in (("all", np.ones(len(val), bool)), ("seen", seen), ("unseen", ~seen)):
            P = [preds[i] for i in np.where(mask)[0]]
            G = [gold[i] for i in np.where(mask)[0]]
            out[name] = (recall_at_k(P, G, 10), recall_at_k(P, G, 50))
        return out

    def show(tag, r):
        print(f"[{tag}] all R@10={r['all'][0]:.4f} R@50={r['all'][1]:.4f} | "
              f"seen R@10={r['seen'][0]:.4f} | unseen R@10={r['unseen'][0]:.4f}")

    show("bi only", evaluate(0.0, 0.0))
    best = (-1, None)
    for lam, mu in itertools.product([0.5, 1.0, 2.0, 4.0], [0.3, 0.4, 0.5, 0.6, 0.7]):
        r = evaluate(lam, mu)
        if r["all"][0] > best[0]:
            best = (r["all"][0], (lam, mu), r)
    show(f"best lam={best[1][0]} mu={best[1][1]}", best[2])


if __name__ == "__main__":
    main()
