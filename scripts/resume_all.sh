#!/usr/bin/env bash
# Resume everything after an interrupt (power cut, reboot): the rest of round 10, then round 11.
# Round-10 steps are skipped when their result file already exists; round 11 has its own
# done markers and chunk files. Run from the repo root:
#   PY=/path/to/python bash scripts/resume_all.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"
L6=cross-encoder/ms-marco-MiniLM-L-6-v2

need() {  # need <result file> <name> <args...>: run unless the result already exists
  local out=$1 name=$2; shift 2
  if [ -f "$out" ]; then echo "=== $name  already done, skipped" | tee -a "$LOG/summary.txt"; return; fi
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "    exit=$rc  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save)" | tail -n 12 >> "$LOG/summary.txt"
  [ $rc -eq 0 ] || { echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; }
}

COMMON="--cand outputs/cand_long --agg mean --n-neg 7 --neg-depth 100 --epochs 2 --rerank-k 100
        --eval-k 50 --score-bs 128 --vram-frac 0.7"
R3=outputs/ce_review3_k100
R2=outputs/ce_review2_long_k100
R1=outputs/ce_review_long_k100
R5=outputs/ce_review5_k100
R6=outputs/ce_review6_k100

# rest of round 10
need submissions/v37_review5_k100.csv review5_score src/review_ce.py $COMMON --skip-train --max-len 512 \
     --ckpt outputs/cross_review5.pt --save-scores $R5 --submit submissions/v37_review5_k100.csv
need submissions/v38_review5_3_2.csv ens_r5_r3_r2 src/ensemble_ce.py --k 100 --scores $R5 $R3 $R2 \
     --submit submissions/v38_review5_3_2.csv
need submissions/v39_review3_5_2.csv ens_r3_r5_r2 src/ensemble_ce.py --k 100 --scores $R3 $R5 $R2 \
     --submit submissions/v39_review3_5_2.csv
if [ -f outputs/cross_review6.pt ] && [ ! -f submissions/v40_review6_k100.csv ]; then
  REV6="--skip-train"            # trained before the interrupt: only score
else
  REV6="--batch-size 2 --accum 2"
fi
need submissions/v40_review6_k100.csv review6 src/review_ce.py $COMMON --base-model $L6 --max-len 384 $REV6 \
     --ckpt outputs/cross_review6.pt --save-scores $R6 --submit submissions/v40_review6_k100.csv
need submissions/v41_review3_all.csv ens_r3_all src/ensemble_ce.py --k 100 --scores $R3 $R5 $R6 $R2 $R1 \
     --submit submissions/v41_review3_all.csv
grep -q "round 10b done" "$LOG/summary.txt" || echo "=== round 10b done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

# round 11 (resumable by itself)
bash scripts/auto_round11.sh
