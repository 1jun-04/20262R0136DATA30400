#!/usr/bin/env bash
# Fast reproduction of the final submission (Kaggle 0.85466) from the released
# candidate lists and cross-encoder scores (see README, "Released files").
#
#   stage 3  learned fusion of five review cross-encoders over the top-200 candidates
#   stage 4  training-review evidence for candidates that are training products
#   stage 5  one-target-per-product cap  ->  submissions/2022320302_final.csv
#
# CPU is enough for stages 3 and 5; stage 4 encodes training reviews with the
# fine-tuned bi-encoder (outputs/ft_long.pt) and uses a GPU if one is available.
# Run from the repository root:  bash scripts/reproduce_final.sh
set -euo pipefail
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
STUDENT_ID=2022320302

need() { [ -e "$1" ] || { echo "missing $1 (download the released files, see README)"; exit 1; }; }
for f in outputs/cand_ext_train.csv outputs/cand_ext_test.csv outputs/ft_long.pt; do need "$f"; done
SCORES="outputs/ce_review8_k200 outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"
for s in $SCORES; do need "${s}_val.npy"; need "${s}_test.npy"; done
# per-review logits (max/min/std features); review2 has none, as in the final run
for s in outputs/ce_review8_k200 outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200; do
  need "${s}_val_raw.npy"; need "${s}_test_raw.npy"; done
rm -f outputs/ce_review2_k200_val_raw.npy outputs/ce_review2_k200_test_raw.npy

echo "[3/5] learned fusion (logistic regression on validation, top-200)"
"$PY" src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $SCORES \
      --save-probs outputs/ltr66 --submit submissions/v66_ltr_review8_7_3_5_2_k200.csv

echo "[4/5] training-review evidence with interaction features"
"$PY" src/memory_prior.py --probs outputs/ltr66 --test-mode full --interact \
      --save-scores outputs/mem_r16_66i --submit submissions/v85_v66_memory6_interact_full.csv

echo "[5/5] one-target-per-product cap"
"$PY" src/combine_memory.py --runs outputs/mem_r16_66i --weights 1 \
      --submit "submissions/${STUDENT_ID}_final.csv"

echo "Done -> submissions/${STUDENT_ID}_final.csv"
