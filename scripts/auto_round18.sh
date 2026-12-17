#!/usr/bin/env bash
# Round 18: review10 = review8 setup (DeBERTa-v3-base, mean pooling, negatives from the
# top-200) with 512 review tokens instead of 384. Then the learned fusion, the
# training-review evidence with interaction features and the one-target-per-product cap.
# A gate (scripts/gate18.sh) stops the run after validation scoring if review10 does not help.
# Resumable like rounds 12-17. Run from the repo root: bash scripts/auto_round18.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -aE "^\[(best|epoch|stage-2|save|resume|cv|proxy|test)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

R10=outputs/ce_review10_k200
K200="outputs/ce_review8_k200 outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"

step review10 src/review_ce.py --base-model microsoft/deberta-v3-base --cand outputs/cand_ext --agg mean \
     --max-len 512 --n-neg 7 --neg-depth 200 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 200 --score-bs 48 --vram-frac 0.85 --ckpt outputs/cross_review10.pt \
     --save-scores $R10 --submit submissions/v93_review10_k200.csv

step ltr18 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $R10 $K200 \
     --save-probs outputs/ltr94 --submit submissions/v94_ltr_review10_8_7_3_5_2_k200.csv

step r18_mem src/memory_prior.py --probs outputs/ltr94 --test-mode full --interact \
     --save-scores outputs/mem_r18_94i --submit submissions/v95_v94_memory6_interact_full.csv

step r18_cap src/combine_memory.py --runs outputs/mem_r18_94i --weights 1 \
     --submit submissions/v96_v95_cap.csv
