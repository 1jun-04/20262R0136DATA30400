#!/usr/bin/env bash
# Reproduce the final submission end-to-end.
#
# Prerequisites:
#   - data/project_release/ contains catalog.json, train_gold.json,
#     test_queries.json, category_taxonomy.txt
#   - pip install -r requirements.txt
#
# Output: submissions/2022320302_final.csv
set -euo pipefail

STUDENT_ID="2022320302"
export PYTHONPATH="${PYTHONPATH:-}:src"

echo "[1/5] EDA (optional, writes docs/eda_output.txt)"
python src/eda.py > docs/eda_output.txt 2>&1 || true

echo "[2/5] BM25 baseline"
python src/bm25.py --submit submissions/bm25.csv

echo "[3/5] Dense retrieval"
python src/dense.py --submit submissions/dense.csv

echo "[4/5] Learning-to-rank (BM25+dense fused top-100 as candidates)"
# Candidate generation: top-100 from BM25 (reusing dense cache will be added later)
# python src/dense.py --submit submissions/dense_top100.csv --k 100
# python src/rerank.py \
#   --candidates-train outputs/dense_top100_train.csv \
#   --candidates-test  outputs/dense_top100.csv \
#   --candidate-k 100 \
#   --submit submissions/rerank.csv

echo "[5/5] Ensemble + rename to final submission"
python src/ensemble.py \
  --inputs submissions/bm25.csv submissions/dense.csv \
  --submit "submissions/${STUDENT_ID}_final.csv"

echo "Done -> submissions/${STUDENT_ID}_final.csv"
