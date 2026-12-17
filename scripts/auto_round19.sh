#!/usr/bin/env bash
# Round 19: finish review10 (DeBERTa-v3-base, 512 review tokens, review8 setup) and score it
# only on the top-20 of the ltr66 fusion (score_subset.py), as done for review11L.
# The validation gate stops the run if the fusion does not gain >= 0.005 over ltr66 (0.7815).
# Resumable: finished steps are marked in outputs/auto/done, scoring resumes per chunk.
# Run from the repo root: bash scripts/auto_round19.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -aE "^\[(best|epoch|stage-2|save|resume|cv|proxy|test|done)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

R10=outputs/ce_review10s_k200
K200="outputs/ce_review8_k200 outputs/ce_review7_k200 outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200"
SUB="--k 20 --base-model microsoft/deberta-v3-base --max-len 512 --bs 48 --bf16 --vram-frac 0.85 --ckpt outputs/cross_review10.pt"

step review10_train src/review_ce.py --base-model microsoft/deberta-v3-base --cand outputs/cand_ext --agg mean \
     --max-len 512 --n-neg 7 --neg-depth 200 --batch-size 1 --accum 4 --epochs 2 --lr 2e-5 \
     --bf16 --grad-ckpt --resumable --save-every 2000 --eval-last-only --eval-k 50 \
     --rerank-k 200 --score-bs 48 --vram-frac 0.85 --ckpt outputs/cross_review10.pt --train-only

step r10_val_score src/score_subset.py score --split val --idx outputs/idx66_val.npy $SUB --parts outputs/r10_val_parts
step r10_val_asm src/score_subset.py assemble --split val --parts outputs/r10_val_parts --save $R10

if [ ! -f "$DONE/gate19" ]; then
  out=$("$PY" src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $R10 $K200 2>&1 | grep -a "^\[cv\]")
  r=$(echo "$out" | grep -oE "[0-9]\.[0-9]+$")
  echo "=== gate19 $(date '+%m-%d %H:%M')  ltr+review10 val R@10 $r (ltr66 0.7815)" | tee -a "$LOG/summary.txt"
  if awk "BEGIN{exit !($r < 0.7865)}"; then
    echo "    gate19: below 0.7865, stopping round 19" | tee -a "$LOG/summary.txt"
    touch "$LOG/gate19_failed"; exit 0
  fi
  touch "$DONE/gate19"
fi

step r10_test_score src/score_subset.py score --split test --idx outputs/idx66_test.npy $SUB --parts outputs/r10_test_parts
step r10_test_asm src/score_subset.py assemble --split test --parts outputs/r10_test_parts --save $R10

step ltr19 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr --scores $R10 $K200 \
     --save-probs outputs/ltr97 --submit submissions/v97_ltr_review10s_8_7_3_5_2_k200.csv
step r19_mem src/memory_prior.py --probs outputs/ltr97 --test-mode full --interact \
     --save-scores outputs/mem_r19_97i --submit submissions/v98_v97_memory6_interact_full.csv
step r19_cap src/combine_memory.py --runs outputs/mem_r19_97i --weights 1 \
     --submit submissions/v99_v98_cap.csv
echo "=== round 19 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
