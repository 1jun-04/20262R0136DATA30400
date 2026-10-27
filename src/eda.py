"""Exploratory data analysis — aggregate statistics only (no review text printed)."""
from collections import Counter

import numpy as np

from utils.io import load_catalog, load_train, load_test, load_taxonomy


def _pct(n: int, total: int) -> str:
    return f"{n / total * 100:.1f}%"


def main() -> None:
    catalog = load_catalog()
    train = load_train()
    test = load_test()
    taxonomy = load_taxonomy()

    # --- Sizes ---
    print(f"[sizes] catalog={len(catalog):,}  train={len(train):,}  "
          f"test={len(test):,}  taxonomy={len(taxonomy):,}")

    # --- Catalog field completeness ---
    print("\n[catalog field completeness]")
    for field in ("title", "store", "features", "description"):
        n_empty = sum(1 for c in catalog if not c.get(field))
        print(f"  {field:12s} empty: {n_empty:>6,} ({_pct(n_empty, len(catalog))})")

    # Metadata length
    for field in ("title", "features", "description"):
        lengths = [len(c.get(field, "") or "") for c in catalog]
        print(f"  {field:12s} len  "
              f"min={min(lengths)}  med={int(np.median(lengths))}  "
              f"mean={np.mean(lengths):.0f}  max={max(lengths)}")

    # --- Train/test instance structure ---
    print("\n[instance structure]")
    n_reviews_train = Counter(len(t["reviews"]) for t in train)
    n_reviews_test = Counter(len(t["reviews"]) for t in test)
    print(f"  train #reviews per instance: {dict(n_reviews_train)}")
    print(f"  test  #reviews per instance: {dict(n_reviews_test)}")

    # Review text lengths (characters)
    all_review_lens_train = [len(r["text"]) for t in train for r in t["reviews"]]
    print(f"  train review text len (chars): "
          f"min={min(all_review_lens_train)}  med={int(np.median(all_review_lens_train))}  "
          f"mean={np.mean(all_review_lens_train):.0f}  max={max(all_review_lens_train)}")

    all_review_lens_test = [len(r["text"]) for t in test for r in t["reviews"]]
    print(f"  test  review text len (chars): "
          f"min={min(all_review_lens_test)}  med={int(np.median(all_review_lens_test))}  "
          f"mean={np.mean(all_review_lens_test):.0f}  max={max(all_review_lens_test)}")

    # Rating distribution
    ratings = Counter(int(r["rating"]) for t in train for r in t["reviews"])
    print(f"  train rating counts: {dict(sorted(ratings.items()))}")

    # verified_purchase
    v = sum(1 for t in train for r in t["reviews"] if r.get("verified_purchase"))
    tot = sum(len(t["reviews"]) for t in train)
    print(f"  verified_purchase: {v:,}/{tot:,} ({_pct(v, tot)})")

    # helpful_vote distribution
    hvs = [int(r.get("helpful_vote", 0)) for t in train for r in t["reviews"]]
    print(f"  helpful_vote: med={int(np.median(hvs))}  "
          f"mean={np.mean(hvs):.2f}  max={max(hvs)}  "
          f"nonzero={_pct(sum(1 for h in hvs if h > 0), len(hvs))}")

    # --- Train/catalog coverage ---
    cat_ids = {c["item_id"] for c in catalog}
    train_item_ids = {t["item_id"] for t in train}
    print("\n[train vs catalog]")
    print(f"  train unique item_ids: {len(train_item_ids):,}")
    print(f"  train items in catalog: {len(train_item_ids & cat_ids):,} "
          f"({_pct(len(train_item_ids & cat_ids), len(train_item_ids))})")
    print(f"  catalog items NOT in train (unseen): "
          f"{len(cat_ids - train_item_ids):,} ({_pct(len(cat_ids - train_item_ids), len(cat_ids))})")

    # Instances per item (same item can appear in multiple train instances?)
    item_count = Counter(t["item_id"] for t in train)
    print(f"  max instances per item: {item_count.most_common(1)[0][1]}, "
          f"items with >1 instance: "
          f"{sum(1 for _, c in item_count.items() if c > 1):,}")

    # --- Category distribution ---
    print("\n[categories]")
    cats = Counter(t["category_path"] for t in train)
    print(f"  unique category_paths in train: {len(cats):,}")
    print(f"  category_paths in taxonomy: "
          f"{sum(1 for c in cats if c in set(taxonomy)):,}")
    print(f"  top 10 train categories:")
    for cat, cnt in cats.most_common(10):
        depth = cat.count(" > ") + 1
        print(f"    {cnt:>5}  (depth {depth})  {cat}")
    # category depth
    depths = Counter(c.count(" > ") + 1 for c in taxonomy)
    print(f"  taxonomy depth distribution: {dict(sorted(depths.items()))}")


if __name__ == "__main__":
    main()
