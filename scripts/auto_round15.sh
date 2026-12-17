#!/usr/bin/env bash
# Round 15: review-pair cross-encoder over the training reviews of candidates (memory_ce.py),
# added to the training-review evidence model, then the one-target-per-product cap.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p outputs/auto/done
step() { local name=$1; shift; [ -f outputs/auto/done/$name ] && return 0; "$@"; touch outputs/auto/done/$name; }
step r15_train $PY src/memory_ce.py --ckpt outputs/memory_ce.pt
step r15_v79 $PY src/memory_prior.py --ce-ckpt outputs/memory_ce.pt --ce-cache outputs/mce --test-mode full \
    --save-scores outputs/mem79_full --submit submissions/v79_v58_memoryce_full.csv
step r15_v80 $PY src/unique_cap.py --scores outputs/mem79_full --iters 10 --row-mass 0.95 \
    --submit submissions/v80_v79_cap.csv
