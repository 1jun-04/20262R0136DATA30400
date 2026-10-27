# DATA304 Final Project — Review-to-Product Matching

Match five user reviews to the correct product out of a 50,000-item catalog
and return the top-10 candidates per test instance, maximizing **Recall@10**.

- Course: DATA304 (Big Data Analysis), Fall 2026
- Student: 원준서 (2022320302)
- Kaggle team: `korea-dt-26`

## Setup

```bash
# 1. Clone
git clone https://github.com/1jun-04/20262R0136DATA30400.git
cd 20262R0136DATA30400

# 2. Install
pip install -r requirements.txt
```

### Data

Download the dataset from the course drive and extract into `./data/project_release/`:

https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view

The folder must contain:
- `catalog.json` (50,000 products: `item_id, title, store, features, description`)
- `train_gold.json` (20,000 instances: `query_id, item_id, reviews, category_path`)
- `test_queries.json` (19,858 instances: `query_id, reviews`)
- `category_taxonomy.txt` (500 category paths)

## Reproduce

```bash
bash scripts/run_all.sh
# → submissions/2022320302_final.csv
```

The script runs:
1. BM25 lexical baseline (`src/bm25.py`)
2. Dense retrieval with `sentence-transformers/all-MiniLM-L6-v2` (`src/dense.py`)
3. Learning-to-rank reranker fine-tuned with InfoNCE on hard negatives (`src/rerank.py`)
4. Reciprocal Rank Fusion of the above (`src/ensemble.py`)
5. CSV finalization to the required filename (`src/submit.py`)

GPU recommended for steps 2–3 (CUDA auto-detected).

## Repository layout

```
src/
  utils/        seed, io, metrics
  eda.py        aggregate statistics (no review text printed)
  bm25.py       BM25 lexical retrieval (bm25s backend)
  dense.py      sentence-transformers encoding + cosine search
  dense_multi.py per-review max-similarity variant
  rerank.py     learning-to-rank fine-tuning + reranking
  ensemble.py   Reciprocal Rank Fusion
  submit.py     CSV name finalization
scripts/
  run_all.sh    end-to-end reproduction
docs/
  eda_output.txt
report/
  outline.md    8-page report structure (final PDF submitted via LMS)
data/           dataset (gitignored; download separately)
outputs/        embeddings, checkpoints (gitignored)
submissions/    Kaggle CSVs (gitignored)
```

## Reproducibility

Every entry script calls `utils.seed.seed_all(42)` which fixes:
- `random`
- `numpy`
- `torch` (CPU + CUDA)
- cuDNN deterministic mode

## Model & data compliance

- Pretrained models used (`sentence-transformers/all-MiniLM-L6-v2`,
  `cross-encoder/ms-marco-MiniLM-L-6-v2`) are not fine-tuned on Amazon product
  data per their model cards.
- No review text (or summaries/rewrites thereof) is sent to any external LLM
  service during preprocessing, training, or inference.
- No data outside `data/project_release/` is used.

## License

Course project; not for redistribution.
