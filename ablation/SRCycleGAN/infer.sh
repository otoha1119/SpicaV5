#!/bin/bash
# ablation/SRCycleGAN/infer.sh — SR-CycleGAN の推論の入口（**Docker コンテナの中で実行**。ホストからは bash start_ablation.sh <マシン> SRCycleGAN infer --name <run> [--flag]）。
#   run 名（--name）は必ず渡す。読む重みは --epoch（configs/test.yaml は latest）、入力は --input_dir（渡さなければ machines.yaml の eid_dir）。
#   例: bash start_ablation.sh PC1 SRCycleGAN infer --name 2026_1218_0300 --epoch 200 --cases EID-049
#       bash start_ablation.sh PC1 SRCycleGAN infer --name 2026_1218_0300 --input_dir /workspace/DataSet/DataSet_new/EID --tile_size 128
#   出力: configs/test.yaml の results_dir/<run>_<epoch>/<case>/<slice>.png（1024、1ch 16bit、stored = HU + 1400）
set -euo pipefail
cd "$(dirname "$0")"
MACHINE="${SPICA_MACHINE:?SPICA_MACHINE が未設定です。bash start_ablation.sh から起動するか、export SPICA_MACHINE=<machine> してください}"
IFS=$'\t' read -r EID_DIR GPU_GEN RUNS_ROOT < <(python - "$MACHINE" <<'PYEOF'
import sys, yaml
name = sys.argv[1]
m = yaml.safe_load(open("../../configs/machines.yaml", encoding="utf-8"))
if name not in m:
    sys.exit(f"[infer.sh] configs/machines.yaml にエントリ '{name}' がありません。候補: {list(m)}")
keys = ("eid_dir", "gpu_gen", "ablation_runs_checkpoints_dir")
missing = [k for k in keys if k not in m[name]]
if missing:
    sys.exit(f"[infer.sh] machines.yaml の '{name}' にキーがありません: {missing}")
print("\t".join(str(m[name][k]) for k in keys))
PYEOF
)
if [ "$GPU_GEN" = 0 ]; then GPU_IDS="-1"; else GPU_IDS="0"; fi
INPUT_ARGS=(--input_dir "$EID_DIR")
for a in "$@"; do [ "$a" = "--input_dir" ] && INPUT_ARGS=(); done   # --input_dir が渡されていればそちらを使う
python test.py --config configs/test.yaml --checkpoints_dir "$RUNS_ROOT/SRCycleGAN" --gpu_ids "$GPU_IDS" ${INPUT_ARGS[@]+"${INPUT_ARGS[@]}"} "$@"
