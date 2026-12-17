"""Score a review cross-encoder on a subset of each query's candidates.

A large cross-encoder is too slow for all top-200 candidates, so it scores only the
candidates a previous ranking puts first (e.g. the top-50 of the learned fusion).
Work is split into chunks of queries stored as parts/<start>.npz, so several machines
can share one split (one walks forward, the other with --reverse) and a run can stop
at a deadline and resume later.

  score:    python src/score_subset.py score --split test --idx outputs/idx66_test.npy ...
  assemble: python src/score_subset.py assemble --split test --parts ... --save outputs/ce_review11L_k200
The assembled (n, 200) array keeps the cand_ext order and fills unscored candidates with
the row minimum minus one, so it plugs into ltr_fuse.py like the other score files.
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import review_ce
from bm25 import doc_from_item
from rerank import read_candidates
from utils.io import load_catalog, load_train, load_test
from utils.seed import seed_all


def instances(split, val_size=2000):
    return load_train()[-val_size:] if split == "val" else load_test()


def score(args):
    seed_all(42)
    review_ce.AMP_DTYPE = torch.bfloat16 if args.bf16 else torch.float16
    if args.vram_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    deadline = datetime.fromisoformat(args.until).timestamp() if args.until else None
    insts = instances(args.split)
    cand = read_candidates(Path(f"{args.cand}_{'train' if args.split == 'val' else 'test'}.csv"))
    lists = [cand[t["query_id"]] for t in insts]
    idx = np.load(args.idx)[:, :args.k].astype(np.int64)
    catalog = {c["item_id"]: c for c in load_catalog()}
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1,
                                                               dtype=torch.float32).cuda()
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda"))
    parts = Path(args.parts)
    parts.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(insts), args.chunk))
    if args.reverse:
        starts = starts[::-1]
    for i in starts:
        part = parts / f"{i:06d}.npz"
        if part.exists():
            continue
        if deadline and time.time() > deadline:
            print(f"[stop] deadline {args.until} reached", flush=True)
            return
        sub = range(i, min(i + args.chunk, len(insts)))
        pairs = [(r["text"], doc_from_item(catalog[lists[q][j]]))
                 for q in sub for j in idx[q] for r in insts[q]["reviews"][:review_ce.N_REV]]
        s = review_ce.score_pairs_fast(model, tok, pairs, "cuda", args.max_len, bs=args.bs)
        s = s.reshape(len(sub), args.k, review_ce.N_REV)
        tmp = part.with_name(part.stem + ".tmp.npz")
        np.savez(tmp, idx=idx[sub.start:sub.stop], raw=s.astype(np.float32))
        tmp.replace(part)
        print(f"[part] {part.name}  {datetime.now():%m-%d %H:%M}", flush=True)
    print("[done] all parts scored", flush=True)


def assemble(args):
    n = len(instances(args.split))
    raw = np.full((n, args.width, 5), np.nan, np.float32)
    got = 0
    for p in sorted(Path(args.parts).glob("[0-9]*.npz")):
        z = np.load(p)
        i = int(p.stem)
        rows = np.arange(i, i + len(z["idx"]))[:, None]
        raw[rows, z["idx"]] = z["raw"]
        got += len(z["idx"])
    if got < n:
        raise SystemExit(f"only {got}/{n} queries scored")
    mean = raw.mean(-1)
    low = np.nanmin(mean, 1, keepdims=True) - 1.0
    mean = np.where(np.isnan(mean), low, mean)
    raw = np.where(np.isnan(raw), low[..., None], raw)
    np.save(f"{args.save}_{args.split}.npy", mean.astype(np.float32))
    np.save(f"{args.save}_{args.split}_raw.npy", raw.astype(np.float16))
    print(f"[save] {args.save}_{args.split}.npy  ({n} queries)")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--split", choices=["val", "test"], required=True)
    s.add_argument("--idx", required=True, help="(n, >=k) candidate positions to score, best first")
    s.add_argument("--k", type=int, default=50)
    s.add_argument("--cand", default="outputs/cand_ext")
    s.add_argument("--base-model", default="microsoft/deberta-v3-large")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--parts", required=True)
    s.add_argument("--chunk", type=int, default=200)
    s.add_argument("--max-len", type=int, default=384)
    s.add_argument("--bs", type=int, default=64)
    s.add_argument("--bf16", action="store_true")
    s.add_argument("--vram-frac", type=float, default=0.95)
    s.add_argument("--reverse", action="store_true", help="walk the chunks from the end")
    s.add_argument("--until", default=None, help="ISO time; no new chunk is started after it")
    a = sub.add_parser("assemble")
    a.add_argument("--split", choices=["val", "test"], required=True)
    a.add_argument("--parts", required=True)
    a.add_argument("--width", type=int, default=200)
    a.add_argument("--save", required=True)
    args = p.parse_args()
    score(args) if args.cmd == "score" else assemble(args)


if __name__ == "__main__":
    main()
