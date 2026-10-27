"""Score a predictions file against the held-out validation subset of train_gold.

Usage:
    python src/eval_val.py --preds <csv> [--val-size 2000]
"""
import argparse
import csv
from pathlib import Path

from utils.io import load_train
from utils.metrics import recall_at_k


def read_preds(path: Path, k: int = 10) -> dict[str, list[str]]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["query_id"]] = [row[f"item_id_{i}"] for i in range(1, k + 1)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--val-size", type=int, default=2000)
    args = parser.parse_args()

    train = load_train()
    val = train[-args.val_size:]
    preds_by_qid = read_preds(args.preds)

    val_preds, val_gold = [], []
    missing = 0
    for inst in val:
        if inst["query_id"] not in preds_by_qid:
            missing += 1
            continue
        val_preds.append(preds_by_qid[inst["query_id"]])
        val_gold.append(inst["item_id"])
    print(f"[eval] {len(val_gold):,} / {len(val):,} val instances found "
          f"(missing: {missing})")
    for k in (1, 5, 10):
        print(f"  Recall@{k} = {recall_at_k(val_preds, val_gold, k):.4f}")


if __name__ == "__main__":
    main()
