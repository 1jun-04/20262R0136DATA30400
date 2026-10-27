# DATA304 Final Project — Review-to-Product Matching

Match five user reviews to the correct product out of a 50,000-item catalog,
return the top-10 candidates per test instance, and maximize **Recall@10**.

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

# 3. Download data (see below) into ./data/project_release/
```

### Data

Download the dataset archive from the course drive:
https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view

Unzip into `./data/project_release/` so the folder contains:
- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`
- `dummy_baseline.ipynb`

## Reproduce

```bash
bash scripts/run_all.sh
```

Output: `submissions/2022320302_final.csv`

(Pipeline details, intermediate files, and model checkpoints will be documented here as the project progresses.)

## Repository layout

```
src/      source code (data loading, models, retrieval, ranking)
scripts/  shell entrypoints
report/   final report (LaTeX source + PDF)
data/     dataset (gitignored; download separately)
outputs/  embeddings, checkpoints (gitignored)
```

## License

Course project; not for redistribution.
