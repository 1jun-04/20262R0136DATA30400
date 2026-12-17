"""Deeper candidate lists without rescoring the first 100.

split : from a depth-200 run (--deep) and the current top-100 lists (--base), write
        the tail lists (ranks 101-200, products not already in the base) as
        <tail>_{train,test}.csv and the extended lists base + tail as <ext>_{train,test}.csv.
concat: join saved cross-encoder scores of the base (k=100) and of the tail into
        one k=200 score file, aligned with <ext>.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from rerank import read_candidates


def write(path, rows, k):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i + 1}" for i in range(k)])
        for q, items in rows.items():
            w.writerow([q] + items[:k])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["split", "concat"])
    p.add_argument("--base", default="outputs/cand_long")
    p.add_argument("--deep", default="outputs/cand_d200")
    p.add_argument("--tail", default="outputs/cand_tail")
    p.add_argument("--ext", default="outputs/cand_ext")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--scores", nargs=3, metavar=("BASE", "TAIL", "OUT"),
                   help="concat: score prefixes (base k=100, tail, output)")
    args = p.parse_args()

    if args.mode == "split":
        for split in ("train", "test"):
            base = read_candidates(Path(f"{args.base}_{split}.csv"))
            deep = read_candidates(Path(f"{args.deep}_{split}.csv"))
            same = np.mean([base[q][:args.k] == deep[q][:args.k] for q in base])
            tail = {}
            for q, b in base.items():
                seen = set(b[:args.k])
                t = [d for d in deep[q] if d not in seen][:args.k]
                tail[q] = t + [t[-1]] * (args.k - len(t))   # pad (never happens with depth 200)
            write(Path(f"{args.tail}_{split}.csv"), tail, args.k)
            write(Path(f"{args.ext}_{split}.csv"), {q: base[q][:args.k] + tail[q] for q in base}, 2 * args.k)
            print(f"[split] {split}: top-{args.k} identical for {same:.4f} of queries")
    else:
        b, t, o = args.scores
        for split in ("val", "test"):
            s = np.concatenate([np.load(f"{b}_{split}.npy")[:, :args.k], np.load(f"{t}_{split}.npy")], 1)
            np.save(f"{o}_{split}.npy", s)
            print(f"[concat] {o}_{split}.npy {s.shape}")
            # per-review logits (n, k, 5), used by the learned fusion
            rb, rt = Path(f"{b}_{split}_raw.npy"), Path(f"{t}_{split}_raw.npy")
            if rb.exists() and rt.exists():
                r = np.concatenate([np.load(rb)[:, :args.k], np.load(rt)], 1)
                np.save(f"{o}_{split}_raw.npy", r)
                print(f"[concat] {o}_{split}_raw.npy {r.shape}")


if __name__ == "__main__":
    main()
