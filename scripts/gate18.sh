#!/usr/bin/env bash
# Waits for review10's validation scores, then checks the learned fusion on validation.
# Stops round 18 (kills its processes) unless the fusion gains >= 0.005 over ltr66 (0.7815).
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
V=outputs/ce_review10_k200_val.npy
until [ -f "$V" ]; do sleep 300; done
sleep 60
out=$("$PY" src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr \
      --scores outputs/ce_review10_k200 outputs/ce_review8_k200 outputs/ce_review7_k200 \
      outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200 2>&1 | grep -a "^\[cv\]")
r=$(echo "$out" | grep -oE "[0-9]\.[0-9]+$")
echo "=== gate18 $(date '+%m-%d %H:%M')  ltr+review10 val R@10 $r (ltr66 0.7815)" | tee -a outputs/auto/summary.txt
if awk "BEGIN{exit !($r < 0.7865)}"; then
  echo "    gate18: below 0.7865, stopping round 18" | tee -a outputs/auto/summary.txt
  touch outputs/auto/gate18_failed
  powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { (\$_.Name -match '^(python|bash)') -and (\$_.CommandLine -match 'review_ce\.py|auto_round18') } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
else
  echo "    gate18: passed, test scoring continues" | tee -a outputs/auto/summary.txt
fi
