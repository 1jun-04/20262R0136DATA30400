#!/usr/bin/env bash
# Round 14: a second DeBERTa-v3-base review cross-encoder (review8) whose negatives
# come from the top-200 lists (review7 only saw negatives from the top-100, while the
# final ranking now covers the top-200). Scored directly on the top-200, then added
# to the learned fusion of v58.
# Resumable like rounds 12-13. Run from the repo root: bash scripts/auto_round14.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|resume|cv)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

R8=outputs/ce_review8_k200
K200="outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"

step review8 src/review_ce.py --base-model microsoft/deberta-v3-base --cand outputs/cand_ext --agg mean \
     --max-len 384 --n-neg 7 --neg-depth 200 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 200 --score-bs 64 --vram-frac 0.7 --ckpt outputs/cross_review8.pt \
     --save-scores $R8 --submit submissions/v65_review8_k200.csv

step ltr14_r8 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $R8 $K200 \
     --save-probs outputs/ltr66 --submit submissions/v66_ltr_review8_7_3_5_2_k200.csv

# training-review evidence on the new fusion, then the one-target-per-product cap (as v69 -> v73)
step r14_mem src/memory_prior.py --probs outputs/ltr66 --test-mode full      --save-scores outputs/mem81_full --submit submissions/v81_v66_memory6_full.csv
step r14_cap src/unique_cap.py --scores outputs/mem81_full --iters 10 --row-mass 0.95      --submit submissions/v82_v81_cap.csv

echo "=== round 14 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
