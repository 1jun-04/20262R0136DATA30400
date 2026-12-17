#!/usr/bin/env bash
# Round 12: a larger, different reranker - per-review cross-encoder from DeBERTa-v3-base
# (general-domain pretraining only, no ranking or Amazon fine-tuning), then ensembles
# with the MiniLM review cross-encoders.
# Resumable: finished steps leave outputs/auto/done/<name>; training saves its state every
# --save-every batches (<ckpt>.state) and scoring keeps finished chunks (*_parts).
# GPU capped at 70% of the 12 GB card. Run from the repo root: bash scripts/auto_round12.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
DONE=$LOG/done
mkdir -p "$DONE"

step() {  # step <name> <args...>
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "=== $name  already done, skipped" | tee -a "$LOG/summary.txt"; return; fi
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" >> "$LOG/$name.log" 2>&1
  local rc=$?
  echo "    exit=$rc  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|resume|cv|rrf)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

DEB=microsoft/deberta-v3-base
R7=outputs/ce_review7_k100
R5=outputs/ce_review5_k100
R3=outputs/ce_review3_k100
R2=outputs/ce_review2_long_k100
R1=outputs/ce_review_long_k100

# 1. DeBERTa per-review cross-encoder (batch 1 x 4 accumulation, bf16, gradient checkpointing)
step review7 src/review_ce.py --base-model $DEB --cand outputs/cand_long --agg mean \
     --max-len 384 --n-neg 7 --neg-depth 100 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 100 --score-bs 64 --vram-frac 0.7 --ckpt outputs/cross_review7.pt \
     --save-scores $R7 --submit submissions/v47_review7_k100.csv

# 2. ensembles with the MiniLM review cross-encoders
step ens_r7_r3_r2 src/ensemble_ce.py --k 100 --scores $R7 $R3 $R2 --submit submissions/v48_review7_3_2.csv
step ens_r3_r7_r2 src/ensemble_ce.py --k 100 --scores $R3 $R7 $R2 --submit submissions/v49_review3_7_2.csv
step ens_r7_all src/ensemble_ce.py --k 100 --scores $R7 $R3 $R5 $R2 --submit submissions/v50_review7_3_5_2.csv
# top-200 lists (best on Kaggle, v44): MiniLM CEs scored on 200, DeBERTa on the first 100
step ens_r7_k200 src/ensemble_ce.py --cand outputs/cand_ext --k 200 \
     --scores outputs/ce_review3_k200 $R7 outputs/ce_review5_k200 outputs/ce_review2_k200 \
     --submit submissions/v52_review3_7_5_2_k200.csv
step ens_r7first_k200 src/ensemble_ce.py --cand outputs/cand_ext --k 200 \
     --scores $R7 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200 \
     --submit submissions/v53_review7_3_5_2_k200.csv
step ltr_r7 src/ltr_fuse.py --k 100 --model lr --scores $R7 $R3 $R5 $R2 $R1 \
     --submit submissions/v51_ltr_review7_all.csv

echo "=== round 12 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
