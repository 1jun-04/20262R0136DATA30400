#!/usr/bin/env bash
# Round 17: a third DeBERTa-v3-base review cross-encoder (review9), same data as review8
# but the five review logits are pooled with logsumexp (one clearly matching review counts
# more than in the mean). Added to the learned fusion, then the training-review evidence
# with interaction features (as v85) and the one-target-per-product cap (as v87).
# Resumable like rounds 12-14. Run from the repo root: bash scripts/auto_round17.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -aE "^\[(best|epoch|stage-2|save|resume|cv|proxy|test)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

R9=outputs/ce_review9_k200
K200="outputs/ce_review8_k200 outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"

step review9 src/review_ce.py --base-model microsoft/deberta-v3-base --cand outputs/cand_ext --agg lse \
     --max-len 384 --n-neg 7 --neg-depth 200 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 200 --score-bs 64 --vram-frac 0.7 --ckpt outputs/cross_review9.pt \
     --save-scores $R9 --submit submissions/v89_review9_k200.csv

step ltr17 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $R9 $K200 \
     --save-probs outputs/ltr90 --submit submissions/v90_ltr_review9_8_7_3_5_2_k200.csv

step r17_mem src/memory_prior.py --probs outputs/ltr90 --test-mode full --interact \
     --save-scores outputs/mem_r17_90i --submit submissions/v91_v90_memory6_interact_full.csv
step r17_cap src/combine_memory.py --runs outputs/mem_r17_90i --weights 1 --submit submissions/v92_v91_cap.csv

echo "=== round 17 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
