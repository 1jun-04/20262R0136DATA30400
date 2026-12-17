#!/usr/bin/env bash
# Wait for round 6b's ensembles (v21 saved), stop its remaining top-100 steps, start round 7.
cd "$(dirname "$0")/.." || exit 1
until grep -q "v21_long_ens5.csv" outputs/auto/summary.txt; do sleep 30; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.ProcessId -ne \$PID -and (\$_.CommandLine -like '*auto_round6b*' -or \$_.CommandLine -like '*_k100*') } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
sleep 5
echo "=== round 6b stopped before top-100 steps $(date '+%m-%d %H:%M')" >> outputs/auto/summary.txt
bash scripts/auto_round7.sh
