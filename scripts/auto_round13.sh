#!/usr/bin/env bash
# Round 13: the DeBERTa review cross-encoder (review7) on the top-200 lists.
# Only ranks 101-200 are scored (cand_tail) and appended to the k=100 scores,
# as in round 11 for the MiniLM models.
# Resumable like round 12. Run from the repo root: bash scripts/auto_round13.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|stage-2|save|concat|cv|rrf)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

R7=outputs/ce_review7_k200
R3=outputs/ce_review3_k200
R5=outputs/ce_review5_k200
R2=outputs/ce_review2_k200

# 1. DeBERTa scores for ranks 101-200
step tail_review7 src/review_ce.py --skip-train --base-model microsoft/deberta-v3-base \
     --ckpt outputs/cross_review7.pt --cand outputs/cand_tail --agg mean --bf16 \
     --max-len 384 --rerank-k 100 --score-bs 64 --vram-frac 0.7 \
     --save-scores outputs/ce_review7_tail --submit "$LOG/tail_review7.csv"
step cat_review7 src/extend_cand.py concat --scores outputs/ce_review7_k100 outputs/ce_review7_tail $R7

# 2. top-200 submissions
step ens13_r7 src/ensemble_ce.py --cand outputs/cand_ext --k 200 --scores $R7 \
     --submit submissions/v55_review7_k200.csv
step ens13_r7_r3_r2 src/ensemble_ce.py --cand outputs/cand_ext --k 200 --scores $R7 $R3 $R2 \
     --submit submissions/v56_review7_3_2_k200.csv
step ens13_r7_all src/ensemble_ce.py --cand outputs/cand_ext --k 200 --scores $R7 $R3 $R5 $R2 \
     --submit submissions/v57_review7_3_5_2_k200.csv

echo "=== round 13 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
