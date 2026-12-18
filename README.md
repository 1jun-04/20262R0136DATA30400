# DATA304 Final Project — Review-to-Product Matching

Match five user reviews to the correct product out of a 50,000-item catalog
and return the top-10 candidates per test instance, maximizing **Recall@10**.

- Course: DATA304 (Big Data Analysis), Fall 2026
- Student: 원준서 (2022320302)
- Kaggle team: `korea-dt-26`
- Final submission: `submissions/2022320302_final.csv` (public leaderboard Recall@10 **0.85466**)

## Setup

```bash
git clone https://github.com/1jun-04/20262R0136DATA30400.git
cd 20262R0136DATA30400
pip install -r requirements.txt   # install the CUDA build of torch first (pytorch.org)
```

Tested with Python 3.10 on Windows (Git Bash) and one 12 GB CUDA GPU.

### Data

Download the dataset from the course drive and extract it into `./data/project_release/`:

https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view

The folder must contain `catalog.json`, `train_gold.json`, `test_queries.json` and
`category_taxonomy.txt`.

## Reproduce the final submission

There are two ways. Both write `submissions/2022320302_final.csv`.

### A. From the released intermediate files (about 5 minutes)

Training the five cross-encoders and scoring 200 candidates for every query takes
several GPU-days, so the candidate lists and cross-encoder scores used for the final
submission are released on Google Drive.

1. Download `final_outputs.zip` (299 MB): https://drive.google.com/file/d/1SegBXDYU9LrBG4pJBwMbDf-qUEtKW41Y/view
2. Extract it in the repository root. This creates `outputs/` with the files listed below.
3. Run

```bash
bash scripts/reproduce_final.sh
```

This runs the last three stages (learned fusion, training-review evidence,
one-target-per-product cap). We checked that it rebuilds the submitted file
byte for byte in a fresh clone.

| file in `outputs/` | content |
|---|---|
| `cand_ext_{train,test}.csv` | top-200 candidates per query (stage 1) |
| `ft_long.pt` | fine-tuned bi-encoder (used again in the training-review stage) |
| `ce_review{8,7,3,5,2}_k200_{val,test}.npy` | cross-encoder scores, queries x 200 candidates |
| `ce_review{8,7,3,5}_k200_{val,test}_raw.npy` | the same scores per review (queries x 200 x 5) |

The five cross-encoder checkpoints (`cross_review{2,3,5,7,8}.pt`) are in
`model_checkpoints.zip` (1.9 GB): https://drive.google.com/file/d/1MhKyVDkhojwTLWl5LgIdnGUrHA3lfFTh/view . They are not needed for A; they let you
recompute the score files with `src/review_ce.py --skip-train`.

### B. Everything from the raw data

```bash
bash scripts/run_all.sh
```

Runs the baselines and all stages in order (bi-encoder training, candidate generation,
five cross-encoders, then `reproduce_final.sh`). Each step leaves a marker in
`outputs/done/`, so the script can be restarted after an interruption and continues
with the first unfinished step. Retraining on a different GPU or library version can
change the scores slightly because some GPU kernels are not deterministic, so use A to
check the exact submitted file.

## Pipeline

```
reviews (5 per query) + catalog (50,000 products)
  │
  ├─ 1. candidates       bi-encoder (all-MiniLM-L6-v2, fine-tuned with hard negatives, 512 tokens)
  │                      max-similarity over the 5 reviews, RRF with BM25  →  top-200 products
  ├─ 2. cross-encoders   each review paired with the product text, 5 logits averaged
  │                      review2/3/5: ms-marco-MiniLM-L-12-v2 (256/384/512 tokens)
  │                      review7/8:   DeBERTa-v3-base (384 tokens; negatives from top-100 / top-200)
  ├─ 3. learned fusion   logistic regression over the 5 score sets, ranks and per-review spread
  │                      (trained on the 2,000 held-out training queries)
  ├─ 4. training-review  ~53% of targets are training products: for such candidates, similarity
  │     evidence         and time distance between the query reviews and that product's
  │                      training reviews, combined with the fusion score by a logistic model
  └─ 5. cap              each product is the target of at most one query: Sinkhorn-style
                         adjustment across all test queries  →  top-10 per query
```

Validation: the last 2,000 training instances are held out (`--val-size 2000`); their
Recall@10 tracked the Kaggle score within about ±0.015.

## Results (Kaggle public leaderboard, Recall@10)

| method | file | Recall@10 |
|---|---|---|
| BM25 | `submissions/bm25.csv` | 0.19810 |
| Dense retrieval (all-MiniLM-L6-v2, no fine-tuning) | `submissions/dense.csv` | 0.35693 |
| Fine-tuned bi-encoder (learning to rank, InfoNCE with hard negatives) | `submissions/finetuned.csv` | 0.56279 |
| + review cross-encoders + learned fusion (four cross-encoders, before review8) | `v58` | 0.78124 |
| + training-review evidence + cap (final) | `2022320302_final.csv` | **0.85466** |

The full list of attempts and ablations is in `docs/experiments.md` and the report.

## Repository layout

```
src/
  utils/            seed, io, metrics
  bm25.py           BM25 baseline (bm25s)
  dense.py          dense retrieval baseline
  dense_multi.py    per-review max-similarity dense retrieval
  candidates.py     top-100 candidates for training the bi-encoder
  rerank.py         bi-encoder fine-tuning (learning to rank, hard negatives)
  fuse.py           bi-encoder + BM25 fusion, candidate lists
  extend_cand.py    top-200 candidate lists, concatenation of score files
  review_ce.py      per-review cross-encoder (training and scoring)
  ltr_fuse.py       learned fusion of the cross-encoders
  memory_prior.py   training-review evidence
  combine_memory.py / unique_cap.py   one-target-per-product cap
  (other files)     earlier attempts kept for the experiment log
scripts/
  reproduce_final.sh   final stages from released files (A)
  run_all.sh           full pipeline (B)
  auto_round*.sh       experiment rounds as they were run (log only)
docs/
  experiments.md       experiment log
  eda_output.txt
data/          dataset (gitignored, download separately)
outputs/       candidates, scores, checkpoints (gitignored, see A)
submissions/   Kaggle CSVs (gitignored)
```

## Reproducibility

Every training and scoring script calls `utils.seed.seed_all(42)`, which sets
`random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`,
`torch.cuda.manual_seed_all(42)`, `PYTHONHASHSEED` and cuDNN deterministic mode.

## Models, data and LLM use

- Pretrained models: `sentence-transformers/all-MiniLM-L6-v2`,
  `cross-encoder/ms-marco-MiniLM-L-12-v2` (MS MARCO passages) and
  `microsoft/deberta-v3-base` (general text, He et al., arXiv:2111.09543).
  According to their model cards none of them was fine-tuned on Amazon product data.
- Only the provided files in `data/project_release/` are used.
- No external LLM API is called anywhere in the pipeline, so there are no prompt/response
  logs. Review text is never sent to an external service.

## License

Course project; not for redistribution.
