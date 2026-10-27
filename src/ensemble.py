"""Reciprocal Rank Fusion of multiple ranked lists into a final top-10 submission."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from bm25 import write_submission


def read_ranked(path: Path) -> dict[str, list[str]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rank_cols = [c for c in reader.fieldnames if c.startswith("item_id_")]
        rank_cols.sort(key=lambda c: int(c.split("_")[-1]))
        for row in reader:
            out[row["query_id"]] = [row[c] for c in rank_cols if row.get(c)]
    return out


def rrf(ranked_lists: list[dict[str, list[str]]], k: int = 60, topk: int = 10) -> dict[str, list[str]]:
    all_qids = set()
    for rl in ranked_lists:
        all_qids.update(rl.keys())
    fused = {}
    for qid in all_qids:
        scores: dict[str, float] = defaultdict(float)
        for rl in ranked_lists:
            for rank, item in enumerate(rl.get(qid, []), start=1):
                scores[item] += 1.0 / (k + rank)
        top = sorted(scores.items(), key=lambda x: -x[1])[:topk]
        fused[qid] = [item for item, _ in top]
    return fused


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help="submission CSVs to fuse")
    parser.add_argument("--k", type=int, default=60, help="RRF constant")
    parser.add_argument("--submit", type=Path, default=Path("submissions/ensemble.csv"))
    args = parser.parse_args()

    print(f"[inputs] {[str(p) for p in args.inputs]}")
    rankings = [read_ranked(p) for p in args.inputs]
    fused = rrf(rankings, k=args.k, topk=10)

    # preserve original query order from the first input
    reader = csv.DictReader(args.inputs[0].open("r", encoding="utf-8"))
    qids = [row["query_id"] for row in reader]
    preds = [fused.get(qid, []) for qid in qids]

    write_submission(args.submit, qids, preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
