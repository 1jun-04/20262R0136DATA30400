"""Rename / copy a method's CSV to the final `<studentID>_final.csv` submission path."""
import argparse
import csv
import shutil
from pathlib import Path

STUDENT_ID = "2022320302"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path,
                        default=Path(f"submissions/{STUDENT_ID}_final.csv"))
    args = parser.parse_args()

    assert args.src.exists(), f"{args.src} not found"
    # sanity-check CSV format
    with args.src.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
        assert reader.fieldnames == expected, \
            f"columns mismatch: {reader.fieldnames} vs {expected}"
        n = sum(1 for _ in reader)
    print(f"[check] {args.src} has {n:,} rows with correct columns.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.src, args.out)
    print(f"[submit] copied -> {args.out}")


if __name__ == "__main__":
    main()
