#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

DATASETS=("PSM" "MSL" "SMAP" "SMD" "SWaT")
declare -A ENC_IN=(
    [PSM]=25
    [MSL]=55
    [SMAP]=25
    [SMD]=38
    [SWaT]=51
)

MODEL_NAME="Transition_JEPA"
RUN_ID="$(date +"%Y%m%d_%H%M%S")"
LOG_DIR="${PROJECT_ROOT}/logs/${MODEL_NAME}/${RUN_ID}"
mkdir -p "${LOG_DIR}"

for ds in "${DATASETS[@]}"; do
    echo "[RUN] ${ds} channels=${ENC_IN[$ds]}"
    python -u run.py         --model "${MODEL_NAME}"         --data "${ds}"         --root_path "./dataset"         --seq_len 100         --patch_len 20         --horizon 100         --num_codes 64         --n_basis 16         --alpha_graph 0.5         --gap 1         --batch_size 128         --pretrain_epochs 10         --train_epochs 25         --patience 3         --pretrain_lr 5e-4         --learning_rate 1e-3         --weight_decay 5e-5         --seed 2021         --itr 3         --use_gpu True         --gpu "${GPU:-0}"         > "${LOG_DIR}/${ds}.log" 2>&1
    echo "[DONE] ${ds}"
done

python - "${PROJECT_ROOT}/results/${MODEL_NAME}" "${LOG_DIR}/summary.csv" <<'PY'
import csv
import glob
import json
import os
import sys

res_dir, out_csv = sys.argv[1], sys.argv[2]
rows = []
for path in sorted(glob.glob(os.path.join(res_dir, '*.json'))):
    with open(path, encoding='utf-8') as f:
        rows.append(json.load(f))

if rows:
    keys = sorted({k for r in rows for k in r})
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print('Saved CSV summary:', out_csv)
PY
