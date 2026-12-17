"""Category agreement as an extra ranking signal.

Train instances carry a `category_path` (500 leaf categories); catalog items
do not. Two TF-IDF + logistic-regression classifiers are fit on the training
split only:
  product text -> category   (applied to all 50k catalog items)
  review text  -> category   (applied to val / test queries)
For a (query, product) pair the agreement score is sum_c p(c|q) * p(c|d).
Outputs: outputs/cat_doc.npy (N, C), outputs/cat_query_{val,test}.npy.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from bm25 import doc_from_item, query_from_instance
from utils.io import load_catalog, load_train, load_test
from utils.seed import seed_all


def fit_predict(train_x, train_y, pred_xs, max_features, C):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(train_x)
    clf = LogisticRegression(C=C, max_iter=200)
    clf.fit(X, train_y)
    return clf.classes_, [clf.predict_proba(vec.transform(x)).astype(np.float32) for x in pred_xs]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--full-train", action="store_true", help="also fit on the val split")
    p.add_argument("--max-features", type=int, default=200000)
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = p.parse_args()
    seed_all(42)

    catalog, train_all, test = load_catalog(), load_train(), load_test()
    by_id = {c["item_id"]: c for c in catalog}
    train, val = train_all[:-args.val_size], train_all[-args.val_size:]
    fit = train_all if args.full_train else train
    y = [t["category_path"] for t in fit]

    classes, (p_doc, p_val_items) = fit_predict(
        [doc_from_item(by_id[t["item_id"]]) for t in fit], y,
        [[doc_from_item(c) for c in catalog], [doc_from_item(by_id[t["item_id"]]) for t in val]],
        args.max_features, args.C)
    print(f"[doc clf] val item accuracy={np.mean(classes[p_val_items.argmax(1)] == np.array([t['category_path'] for t in val])):.4f}")

    classes_q, (p_val, p_test) = fit_predict(
        [query_from_instance(t) for t in fit], y,
        [[query_from_instance(t) for t in val], [query_from_instance(t) for t in test]],
        args.max_features, args.C)
    assert list(classes_q) == list(classes)
    gold_cat = np.array([t["category_path"] for t in val])
    print(f"[query clf] val accuracy={np.mean(classes[p_val.argmax(1)] == gold_cat):.4f}  "
          f"top5={np.mean([g in classes[np.argsort(-r)[:5]] for g, r in zip(gold_cat, p_val)]):.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "cat_doc.npy", p_doc.astype(np.float16))
    np.save(args.out_dir / "cat_query_val.npy", p_val.astype(np.float16))
    np.save(args.out_dir / "cat_query_test.npy", p_test.astype(np.float16))
    print(f"[save] {args.out_dir}/cat_*.npy")


if __name__ == "__main__":
    main()
