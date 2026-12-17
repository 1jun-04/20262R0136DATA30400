#!/usr/bin/env bash
# Round 13b: learned fusion (the method of v51) on the top-200 lists, and a
# gradient-boosting variant of v51. CPU only, a few minutes.
# Needs round 13 (review7 scores for ranks 101-200). Run from the repo root.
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|save|concat|cv|rrf)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

# per-review logits for the top-200 (the k=200 score files were built without them)
step rawcat_review3 src/extend_cand.py concat --scores outputs/ce_review3_k100 outputs/ce_review3_tail outputs/ce_review3_k200
step rawcat_review5 src/extend_cand.py concat --scores outputs/ce_review5_k100 outputs/ce_review5_tail outputs/ce_review5_k200

K200="outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"
K100="outputs/ce_review7_k100 outputs/ce_review3_k100 outputs/ce_review5_k100 outputs/ce_review2_long_k100 outputs/ce_review_long_k100"

step ltr13_k200 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $K200 \
     --submit submissions/v58_ltr_review7_3_5_2_k200.csv
step ltr13_k100_4 src/ltr_fuse.py --k 100 --model lr --scores ${K100% *} \
     --submit submissions/v59_ltr_review7_3_5_2_k100.csv
step ltr13_k100_gbm src/ltr_fuse.py --k 100 --model gbm --scores $K100 \
     --submit submissions/v60_ltr_gbm_review7_all.csv

echo "=== round 13b done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
