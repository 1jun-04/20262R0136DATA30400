#!/usr/bin/env bash
# Round 16: training-review evidence on the round-14 fusion, variants saved with
# out-of-fold proxy scores so they can be compared and combined.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
mkdir -p outputs/auto/done
step() { local name=$1; shift; [ -f outputs/auto/done/$name ] && return 0
         echo "=== $name start $(date '+%m-%d %H:%M')" >> outputs/auto/summary.txt
         "$PY" "$@" > outputs/auto/$name.log 2>&1
         tr '\r' '\n' < outputs/auto/$name.log | grep -a "^\[proxy\]\|^\[test\]" >> outputs/auto/summary.txt
         touch outputs/auto/done/$name; }
step r16_m58 src/memory_prior.py --probs outputs/ltr58 --test-mode full --save-scores outputs/mem_r16_58 \
     --submit submissions/v83_v58_memory6_full.csv
step r16_m66 src/memory_prior.py --probs outputs/ltr66 --test-mode full --save-scores outputs/mem_r16_66 \
     --submit submissions/v84_v66_memory6_full.csv
step r16_m66i src/memory_prior.py --probs outputs/ltr66 --test-mode full --interact --save-scores outputs/mem_r16_66i \
     --submit submissions/v85_v66_memory6_interact_full.csv
echo "=== round 16 done $(date '+%m-%d %H:%M')" >> outputs/auto/summary.txt
