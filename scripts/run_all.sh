#!/usr/bin/env bash
# Full pipeline from the raw data to the final submission (Kaggle 0.85466).
#
# Prerequisites:
#   - data/project_release/ contains catalog.json, train_gold.json,
#     test_queries.json, category_taxonomy.txt
#   - pip install -r requirements.txt, one CUDA GPU (developed on 12 GB)
#
# Training the five review cross-encoders and scoring 200 candidates per query
# takes several GPU-days in total (times below are on an RTX 4070 class GPU).
# To skip stages 1-3, download the released candidate lists and scores and run
# scripts/reproduce_final.sh instead (README, "Released files").
#
# Every step writes a marker to outputs/done/, so the script can be restarted
# after an interruption and continues with the first unfinished step.
# Run from the repository root:  bash scripts/run_all.sh
set -uo pipefail
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
STUDENT_ID=2022320302
DONE=outputs/done
mkdir -p "$DONE" outputs/logs submissions

step() {  # step <name> <python args...>
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "=== $name (done, skipped)"; return; fi
  echo "=== $name  $(date '+%m-%d %H:%M')"
  "$PY" "$@" 2>&1 | tee "outputs/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "step $name failed (exit $rc)"; exit "$rc"; fi
  touch "$DONE/$name"
}

DEB=microsoft/deberta-v3-base
VRAM="--vram-frac 0.7"

# ---------------------------------------------------------------------------
# 0. baselines for the report table (BM25, dense retrieval, fine-tuned bi-encoder)
step bm25      src/bm25.py --submit submissions/bm25.csv
step dense     src/dense.py --submit submissions/dense.csv
step finetuned src/rerank.py --submit submissions/finetuned.csv --ckpt outputs/finetuned.pt

# ---------------------------------------------------------------------------
# 1. first stage: per-review dense candidates -> bi-encoder fine-tuned with hard
#    negatives (512 tokens) -> RRF with BM25 -> top-100 / top-200 candidate lists
step dense_multi src/dense_multi.py --submit submissions/dense_multi.csv
step candidates  src/candidates.py --k 100
step ft_long     src/rerank.py --max-len 512 --grad-ckpt --epochs 3 \
                 --ckpt outputs/ft_long.pt --submit submissions/ft_long.csv
step cand_long   src/fuse.py --ckpt outputs/ft_long.pt --max-len 512 \
                 --cand-out outputs/cand_long --submit submissions/ft_long_fused.csv
step cand_d200   src/fuse.py --ckpt outputs/ft_long.pt --max-len 512 --depth 200 \
                 --cand-out outputs/cand_d200 --submit submissions/ft_long_fused_d200.csv
step cand_ext    src/extend_cand.py split   # -> cand_tail (ranks 101-200), cand_ext (1-200)

# ---------------------------------------------------------------------------
# 2. review cross-encoders: each of the five reviews is paired with the product
#    text, the five logits are averaged. Negatives come from the candidate lists.
#    Ranks 1-100 are scored right after training, ranks 101-200 afterwards.
score_tail() {  # score_tail <name> <ckpt> <max_len> [extra args]
  local n=$1 ck=$2 len=$3; shift 3
  step "tail_$n" src/review_ce.py --skip-train --ckpt "$ck" --cand outputs/cand_tail --agg mean \
       --max-len "$len" --rerank-k 100 --score-bs 128 $VRAM "$@" \
       --save-scores "outputs/ce_${n}_tail" --submit "submissions/tail_${n}.csv"
  step "cat_$n" src/extend_cand.py concat --scores "$K100_OUT" "outputs/ce_${n}_tail" "outputs/ce_${n}_k200"
}

# review2: MiniLM-L12 cross-encoder, 256 tokens, 5 negatives
step review2 src/review_ce.py --cand outputs/cand_long --agg mean --n-neg 5 --batch-size 4 \
     --max-len 256 --epochs 3 --rerank-k 50 $VRAM --ckpt outputs/cross_review2.pt \
     --save-scores outputs/ce_review2_long --submit submissions/review2.csv
step review2_k100 src/review_ce.py --skip-train --ckpt outputs/cross_review2.pt --cand outputs/cand_long \
     --agg mean --max-len 256 --rerank-k 100 $VRAM --save-scores outputs/ce_review2_long_k100 \
     --submit submissions/review2_k100.csv
K100_OUT=outputs/ce_review2_long_k100; score_tail review2 outputs/cross_review2.pt 256
# the final fusion used review2 without per-review logits (24 features); keep it that way
rm -f outputs/ce_review2_k200_val_raw.npy outputs/ce_review2_k200_test_raw.npy

# review3: MiniLM-L12, 384 tokens, 7 negatives from the top-100
step review3 src/review_ce.py --cand outputs/cand_long --agg mean --max-len 384 --n-neg 7 --neg-depth 100 \
     --batch-size 2 --accum 2 --epochs 2 --rerank-k 100 --eval-k 50 --score-bs 128 $VRAM \
     --ckpt outputs/cross_review3.pt --save-scores outputs/ce_review3_k100 --submit submissions/review3_k100.csv
K100_OUT=outputs/ce_review3_k100; score_tail review3 outputs/cross_review3.pt 384

# review5: MiniLM-L12, 512 tokens
step review5 src/review_ce.py --cand outputs/cand_long --agg mean --n-neg 7 --neg-depth 100 --epochs 2 \
     --rerank-k 100 --eval-k 50 --score-bs 128 $VRAM --max-len 512 --batch-size 1 --accum 4 \
     --ckpt outputs/cross_review5.pt --save-scores outputs/ce_review5_k100 --submit submissions/review5_k100.csv
K100_OUT=outputs/ce_review5_k100; score_tail review5 outputs/cross_review5.pt 512

# review7: DeBERTa-v3-base, 384 tokens, negatives from the top-100
step review7 src/review_ce.py --base-model $DEB --cand outputs/cand_long --agg mean \
     --max-len 384 --n-neg 7 --neg-depth 100 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 100 --score-bs 64 $VRAM --ckpt outputs/cross_review7.pt \
     --save-scores outputs/ce_review7_k100 --submit submissions/review7_k100.csv
K100_OUT=outputs/ce_review7_k100; score_tail review7 outputs/cross_review7.pt 384 --base-model $DEB --bf16 --score-bs 64

# review8: DeBERTa-v3-base, negatives from the top-200, scores all 200 directly
step review8 src/review_ce.py --base-model $DEB --cand outputs/cand_ext --agg mean \
     --max-len 384 --n-neg 7 --neg-depth 200 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 200 --score-bs 64 $VRAM --ckpt outputs/cross_review8.pt \
     --save-scores outputs/ce_review8_k200 --submit submissions/review8_k200.csv

# ---------------------------------------------------------------------------
# 3-5. learned fusion, training-review evidence, one-target-per-product cap
bash scripts/reproduce_final.sh
