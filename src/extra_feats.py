"""Extra per-candidate features for the learned fusion (top-200 lists, cand_ext).

  feat_bi   : fine-tuned bi-encoder cosine, concatenated query and max over the 5 reviews
  feat_bm25 : BM25 score of the candidate for the concatenated reviews
  mem       : for candidates that are training products, cosine between this query and
              the training query (5 reviews) of that product; 0 otherwise.
              Validation uses only the other training instances, so for validation the
              gold product never has a training query (see prior.py); mem is therefore
              not used as a learned feature, only as a fixed test-time bonus.
Outputs: outputs/{feat_bi,feat_bm25,mem,seen}_{val,test}.npy
"""
import argparse
from pathlib import Path

import bm25s
import numpy as np
import torch
from transformers import AutoTokenizer

from bm25 import doc_from_item, query_from_instance, tokenize
from rerank import BASE_MODEL, BiEncoder, encode_texts, read_candidates
from utils.io import load_catalog, load_train, load_test
from utils.seed import seed_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_ext")
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--ckpt", default="outputs/ft_long.pt")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--val-size", type=int, default=2000)
    args = p.parse_args()
    seed_all(42)
    device = "cuda"

    catalog, train, test = load_catalog(), load_train(), load_test()
    idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    val, rest = train[-args.val_size:], train[:-args.val_size]
    cand_tr = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_te = read_candidates(Path(f"{args.cand}_test.csv"))
    splits = {"val": (val, [cand_tr[t["query_id"]][:args.k] for t in val],
                      {t["item_id"]: j for j, t in enumerate(rest)}),
              "test": (test, [cand_te[t["query_id"]][:args.k] for t in test],
                       {t["item_id"]: j for j, t in enumerate(train)})}

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = BiEncoder(BASE_MODEL).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    enc = lambda xs: encode_texts(model, tok, xs, device, args.max_len).half()
    with torch.no_grad():
        doc = enc([doc_from_item(c) for c in catalog])
        train_q = enc([query_from_instance(t) for t in train])
        q_emb = {s: enc([query_from_instance(t) for t in insts]) for s, (insts, _, _) in splits.items()}
        r_emb = {s: enc([r["text"] for t in insts for r in t["reviews"]]).view(len(insts), 5, -1)
                 for s, (insts, _, _) in splits.items()}
    print("[encode] done", flush=True)

    retriever = bm25s.BM25()
    retriever.index([tokenize(doc_from_item(c)) for c in catalog], show_progress=False)

    for s, (insts, lists, seen) in splits.items():
        ci = np.array([[idx[d] for d in l] for l in lists])                         # (n, k)
        # training query of each candidate (row of train_q, since `rest` = train[:len(rest)]);
        # -1 if the candidate is not a training product
        tq = np.array([[seen.get(x, -1) for x in l] for l in lists])
        flag = tq >= 0
        bi = np.zeros((len(insts), args.k, 2), dtype=np.float32)
        mem = np.zeros((len(insts), args.k), dtype=np.float32)
        with torch.no_grad():
            for a in range(0, len(insts), 500):
                b = slice(a, a + 500)
                d = doc[torch.tensor(ci[b], device=device)]                          # (m, k, h)
                bi[b, :, 0] = torch.einsum("nh,nkh->nk", q_emb[s][b], d).float().cpu().numpy()
                bi[b, :, 1] = torch.einsum("nrh,nkh->nrk", r_emb[s][b], d).amax(1).float().cpu().numpy()
                m = train_q[torch.tensor(np.where(flag[b], tq[b], 0), device=device)]
                mem[b] = torch.einsum("nh,nkh->nk", q_emb[s][b], m).float().cpu().numpy()
        np.save(f"outputs/feat_bi_{s}.npy", bi)

        bm = np.zeros((len(insts), args.k), dtype=np.float32)
        for i, t in enumerate(insts):
            sc = retriever.get_scores(tokenize(query_from_instance(t)))
            bm[i] = sc[ci[i]]
        np.save(f"outputs/feat_bm25_{s}.npy", bm[..., None])

        np.save(f"outputs/mem_{s}.npy", np.where(flag, mem, 0.0).astype(np.float32))
        np.save(f"outputs/seen_{s}.npy", flag)
        print(f"[{s}] seen frac {flag.mean():.3f}  mem mean (seen) {mem[flag].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
